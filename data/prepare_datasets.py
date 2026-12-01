"""Deterministic dataset loader, split validator, and missingness mask generator for MEARA.

Guarantees:
1. Strict held-out test evaluation on split benchmarks (e.g., Walmart-Amazon test.csv).
2. Deterministic target-attribute dropout masks (seeds 42..51 at 20% and 40%) saved to disk
   so MEARA, all published baselines, and all ablations evaluate on identical inputs.
3. SHA-256 provenance checksums recorded in data/checksums.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


BENCHMARK_SCHEMAS: Dict[str, Dict[str, object]] = {
    "restaurant": {
        "shared_attrs": ["name", "addr", "city", "type"],
        "split_mode": "full_unsupervised",
    },
    "dblp_acm": {
        "shared_attrs": ["title", "authors", "venue", "year"],
        "split_mode": "full_unsupervised",
    },
    "walmart_amazon": {
        "shared_attrs": ["title", "category", "brand", "modelno", "price"],
        "split_mode": "heldout_test",  # Strictly test.csv positives; never pools train/valid
    },
    "abt_buy": {
        "shared_attrs": ["name", "description", "price"],
        "split_mode": "full_unsupervised",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_observed(val: object) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    s = str(val).strip()
    return s != "" and s.lower() not in {"nan", "none", "null", "?"}


def apply_target_dropout(
    df_target: pd.DataFrame,
    shared_attrs: List[str],
    rate: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drop `rate` fraction of observed target attribute cells deterministically."""
    out = df_target.copy()
    if rate <= 0.0:
        obs_count = sum(is_observed(v) for col in shared_attrs for v in out[col])
        return out, {"observed_before": obs_count, "dropped": 0, "observed_after": obs_count}

    rng = np.random.default_rng(seed)
    observed_coords: List[Tuple[int, str]] = []
    for row_idx in range(len(out)):
        for col in shared_attrs:
            if is_observed(out.at[row_idx, col]):
                observed_coords.append((row_idx, col))

    n_obs = len(observed_coords)
    n_drop = int(round(rate * n_obs))
    drop_indices = rng.choice(n_obs, size=n_drop, replace=False) if n_drop > 0 else []

    for idx in drop_indices:
        r_i, col = observed_coords[int(idx)]
        out.at[r_i, col] = "?"

    return out, {
        "observed_before": n_obs,
        "dropped": n_drop,
        "observed_after": n_obs - n_drop,
    }


def load_gold_pairs(raw_dir: Path, split_mode: str) -> pd.DataFrame:
    """Load gold pairs while strictly enforcing held-out test hygiene."""
    if split_mode == "heldout_test":
        test_path = raw_dir / "test.csv"
        if not test_path.exists():
            raise FileNotFoundError(
                f"Expected held-out split file {test_path} for split_mode='heldout_test'."
            )
        df = pd.read_csv(test_path)
        if "label" in df.columns:
            df = df[df["label"] == 1].copy()
        return df[["ltable_id", "rtable_id"]].drop_duplicates().reset_index(drop=True)

    gold_path = raw_dir / "gold.csv"
    if not gold_path.exists():
        raise FileNotFoundError(f"Expected gold mapping file {gold_path}.")
    df = pd.read_csv(gold_path)
    if "label" in df.columns:
        df = df[df["label"] == 1].copy()
    return df[["ltable_id", "rtable_id"]].drop_duplicates().reset_index(drop=True)


def prepare_benchmark(
    name: str,
    raw_root: Path,
    out_root: Path,
    rates: List[float],
    seeds: List[int],
) -> Dict[str, object]:
    spec = BENCHMARK_SCHEMAS[name]
    shared_attrs: List[str] = list(spec["shared_attrs"])
    split_mode: str = str(spec["split_mode"])

    raw_dir = raw_root / name
    src_path = raw_dir / "tableA.csv"
    tgt_path = raw_dir / "tableB.csv"
    if not src_path.exists() or not tgt_path.exists():
        raise FileNotFoundError(
            f"Missing tableA.csv or tableB.csv under {raw_dir}. "
            f"Place raw benchmark CSVs in data/raw/{name}/ first."
        )

    df_src = pd.read_csv(src_path).reset_index(drop=True)
    df_tgt = pd.read_csv(tgt_path).reset_index(drop=True)
    df_gold = load_gold_pairs(raw_dir, split_mode=split_mode)

    matched_src_ids = set(df_gold["ltable_id"].tolist())
    all_src_ids = set(df_src["id"].tolist())
    dangling_pct = 100.0 * (1.0 - len(matched_src_ids & all_src_ids) / max(len(all_src_ids), 1))

    ds_out = out_root / name
    ds_out.mkdir(parents=True, exist_ok=True)
    df_src.to_csv(ds_out / "source.csv", index=False)
    df_gold.to_csv(ds_out / "gold.csv", index=False)

    conditions_meta = []
    for rate in rates:
        run_seeds = [0] if rate == 0.0 else seeds
        for seed in run_seeds:
            masked_tgt, stats = apply_target_dropout(df_tgt, shared_attrs, rate, seed)
            tag = f"miss_{int(round(rate * 100)):02d}_seed_{seed}"
            out_csv = ds_out / f"target_{tag}.csv"
            masked_tgt.to_csv(out_csv, index=False)
            conditions_meta.append(
                {
                    "tag": tag,
                    "missing_rate": rate,
                    "seed": seed,
                    **stats,
                    "sha256": sha256_file(out_csv),
                }
            )

    return {
        "dataset": name,
        "split_mode": split_mode,
        "shared_attrs": shared_attrs,
        "num_source": len(df_src),
        "num_target": len(df_tgt),
        "num_gold": len(df_gold),
        "dangling_source_pct": round(dangling_pct, 2),
        "raw_sha256": {
            "tableA.csv": sha256_file(src_path),
            "tableB.csv": sha256_file(tgt_path),
        },
        "num_conditions": len(conditions_meta),
        "conditions": conditions_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deterministic MEARA benchmark files.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-root", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(BENCHMARK_SCHEMAS.keys()),
        choices=list(BENCHMARK_SCHEMAS.keys()),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    rates = cfg["evaluation"]["missingness_rates"]
    seeds = cfg["evaluation"]["dropout_seeds"]

    manifest = {"project": cfg["project"], "datasets": {}}
    for ds in args.datasets:
        manifest["datasets"][ds] = prepare_benchmark(
            name=ds,
            raw_root=args.raw_root,
            out_root=args.out_root,
            rates=rates,
            seeds=seeds,
        )

    checksum_path = Path("data/checksums.json")
    checksum_path.write_text(json.dumps(manifest, indent=2))
    print(f"Prepared {len(args.datasets)} dataset(s) and wrote {checksum_path}.")


if __name__ == "__main__":
    main()
