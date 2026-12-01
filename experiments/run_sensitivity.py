"""Controlled hyperparameter sensitivity sweeps for MEARA (k and lambda_0) with real CPU timing."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import List

import pandas as pd
import yaml

from data.prepare_datasets import BENCHMARK_SCHEMAS
from experiments.run_meara_suite import build_base_config
from src.metrics import evaluate_alignment
from src.model.meara import MEARAAligner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MEARA k and lambda_0 sensitivity sweeps at 20% missingness.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--prepared-root", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", default=list(BENCHMARK_SCHEMAS.keys()))
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()

    cfg_dict = yaml.safe_load(args.config.read_text())
    dense_encoder = None
    if not args.no_dense:
        from sentence_transformers import SentenceTransformer

        dense_encoder = SentenceTransformer(cfg_dict["representation"]["phrase_encoder"])

    base_cfg = build_base_config(cfg_dict, use_dense=not args.no_dense)
    seeds = cfg_dict["evaluation"]["dropout_seeds"]

    k_rows: List[dict] = []
    lam_rows: List[dict] = []

    for ds in args.datasets:
        ds_dir = args.prepared_root / ds
        attrs = list(BENCHMARK_SCHEMAS[ds]["shared_attrs"])
        df_src = pd.read_csv(ds_dir / "source.csv").reset_index(drop=True)
        df_gold = pd.read_csv(ds_dir / "gold.csv")
        src_map = {rid: i for i, rid in enumerate(df_src["id"].tolist())}

        for seed in seeds:
            df_tgt = pd.read_csv(ds_dir / f"target_miss_20_seed_{seed}.csv").reset_index(drop=True)
            tgt_map = {rid: j for j, rid in enumerate(df_tgt["id"].tolist())}
            gold = {
                (src_map[r.ltable_id], tgt_map[r.rtable_id])
                for r in df_gold.itertuples(index=False)
                if r.ltable_id in src_map and r.rtable_id in tgt_map
            }

            for k_val in [10, 20, 30, 40]:
                out = MEARAAligner(dataclasses.replace(base_cfg, top_k=k_val), dense_encoder).align(df_src, df_tgt, attrs)
                m = evaluate_alignment(out["matches"], out["rankings"], gold, range(len(df_src)))
                k_rows.append({"dataset": ds, "seed": seed, "k": k_val, "runtime_sec": out["runtime_sec"], **m})

            for lam_val in [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]:
                out = MEARAAligner(dataclasses.replace(base_cfg, prior_lambda0=lam_val), dense_encoder).align(df_src, df_tgt, attrs)
                m = evaluate_alignment(out["matches"], out["rankings"], gold, range(len(df_src)))
                lam_rows.append({"dataset": ds, "seed": seed, "lambda0": lam_val, "runtime_sec": out["runtime_sec"], **m})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(k_rows).to_csv(args.out_dir / "meara_sensitivity_k.csv", index=False)
    pd.DataFrame(lam_rows).to_csv(args.out_dir / "meara_sensitivity_lambda0.csv", index=False)
    print(f"Saved sensitivity sweeps to {args.out_dir}/")


if __name__ == "__main__":
    main()
