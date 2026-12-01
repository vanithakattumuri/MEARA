"""Controlled MEARA evaluation & single-factor ablation runner with measured CPU wall-clock timing."""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

from data.prepare_datasets import BENCHMARK_SCHEMAS
from src.metrics import evaluate_alignment
from src.model.meara import MEARAAligner, MEARAConfig


def build_base_config(cfg_dict: dict, use_dense: bool) -> MEARAConfig:
    return MEARAConfig(
        top_k=cfg_dict["blocking"]["top_k"],
        alpha_emb=cfg_dict["representation"]["alpha_emb"],
        alpha_char=cfg_dict["representation"]["alpha_char"],
        alpha_word=cfg_dict["representation"]["alpha_word"],
        numeric_sigma=cfg_dict["representation"]["numeric_sigma"],
        rare_code_max_freq=cfg_dict["representation"]["rare_code_max_freq"],
        gamma_discount=cfg_dict["recovery"]["gamma_discount"],
        text_word_weight=cfg_dict["recovery"]["text_word_weight"],
        text_char_weight=cfg_dict["recovery"]["text_char_weight"],
        pseudo_anchor_threshold=cfg_dict["reliability"]["pseudo_anchor_threshold"],
        margin_floor_epsilon=cfg_dict["reliability"]["margin_floor_epsilon"],
        sharpness_general=cfg_dict["reliability"]["sharpness_general"],
        sharpness_high_collision=cfg_dict["reliability"]["sharpness_high_collision"],
        prior_lambda0=cfg_dict["shrinkage_and_gate"]["prior_lambda0"],
        csls_neighbors_r=cfg_dict["shrinkage_and_gate"]["csls_neighbors_r"],
        csls_beta=cfg_dict["shrinkage_and_gate"]["csls_beta"],
        abstention_tau=cfg_dict["shrinkage_and_gate"]["abstention_tau"],
        use_dense_emb=use_dense,
    )


def get_ablation_variants(base: MEARAConfig) -> Dict[str, MEARAConfig]:
    """Strictly single-factor ablations: each variant modifies exactly one component."""
    return {
        "MEARA_Full": base,
        "wo_char_sim": dataclasses.replace(base, use_char_sim=False),
        "wo_token_id_sim": dataclasses.replace(base, use_token_id_sim=False),
        "wo_cross_field_recovery": dataclasses.replace(base, use_cross_field_recovery=False),
        "wo_bayesian_shrinkage": dataclasses.replace(base, use_bayesian_shrinkage=False),
        "wo_csls_and_gate": dataclasses.replace(base, use_csls_and_gate=False),
        "with_entropy_weights": dataclasses.replace(base, weighting_mode="entropy"),
        "with_uniform_weights": dataclasses.replace(base, weighting_mode="uniform"),
    }


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled MEARA main & ablation suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--prepared-root", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(BENCHMARK_SCHEMAS.keys()),
        choices=list(BENCHMARK_SCHEMAS.keys()),
    )
    parser.add_argument("--ablation", action="store_true", help="Also run all 7 single-factor ablations.")
    parser.add_argument("--no-dense", action="store_true", help="Disable PEARL dense encoder for fast CPU dry-runs.")
    args = parser.parse_args()

    cfg_dict = yaml.safe_load(args.config.read_text())
    dense_encoder = None
    if not args.no_dense:
        from sentence_transformers import SentenceTransformer

        dense_encoder = SentenceTransformer(cfg_dict["representation"]["phrase_encoder"])

    base_cfg = build_base_config(cfg_dict, use_dense=not args.no_dense)
    variants = get_ablation_variants(base_cfg) if args.ablation else {"MEARA_Full": base_cfg}

    rates = cfg_dict["evaluation"]["missingness_rates"]
    seeds = cfg_dict["evaluation"]["dropout_seeds"]
    rows: List[dict] = []

    for ds in args.datasets:
        ds_dir = args.prepared_root / ds
        shared_attrs = list(BENCHMARK_SCHEMAS[ds]["shared_attrs"])
        df_src = pd.read_csv(ds_dir / "source.csv").reset_index(drop=True)
        df_gold = pd.read_csv(ds_dir / "gold.csv")

        src_id_to_idx = {row_id: i for i, row_id in enumerate(df_src["id"].tolist())}

        for rate in rates:
            run_seeds = [0] if rate == 0.0 else seeds
            for seed in run_seeds:
                tag = f"miss_{int(round(rate * 100)):02d}_seed_{seed}"
                df_tgt = pd.read_csv(ds_dir / f"target_{tag}.csv").reset_index(drop=True)
                tgt_id_to_idx = {row_id: j for j, row_id in enumerate(df_tgt["id"].tolist())}
                gold_idx_pairs = {
                    (src_id_to_idx[r.ltable_id], tgt_id_to_idx[r.rtable_id])
                    for r in df_gold.itertuples(index=False)
                    if r.ltable_id in src_id_to_idx and r.rtable_id in tgt_id_to_idx
                }

                for vname, vcfg in variants.items():
                    aligner = MEARAAligner(vcfg, dense_encoder=dense_encoder)
                    out = aligner.align(df_src, df_tgt, shared_attrs)
                    metrics = evaluate_alignment(
                        predicted_matches=out["matches"],
                        rankings=out["rankings"],
                        gold_pairs=gold_idx_pairs,
                        all_source_indices=range(len(df_src)),
                    )
                    rows.append(
                        {
                            "dataset": ds,
                            "variant": vname,
                            "missing_rate": rate,
                            "seed": seed,
                            "runtime_sec": round(out["runtime_sec"], 4),
                            "learned_weights": json.dumps(out["weights"]),
                            **{k: round(v, 4) for k, v in metrics.items()},
                        }
                    )
                    print(
                        f"[{ds} | {tag} | {vname}] F1={metrics['F1']:.2f}% "
                        f"MRR={metrics['MRR']:.2f}% time={out['runtime_sec']:.2f}s"
                    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(rows)
    df_all.to_csv(args.out_dir / "meara_per_condition.csv", index=False)

    summary = (
        df_all.groupby(["dataset", "variant", "missing_rate"], as_index=False)
        .agg(
            MRR_mean=("MRR", "mean"),
            H1_mean=("H@1", "mean"),
            H10_mean=("H@10", "mean"),
            F1_mean=("F1", "mean"),
            F1_sd=("F1", "std"),
            Dangling_F1_mean=("Dangling_F1", "mean"),
            total_runtime_sec=("runtime_sec", "sum"),
        )
    )
    summary.to_csv(args.out_dir / "meara_summary.csv", index=False)

    meta = {
        "project": "MEARA",
        "git_commit": git_commit_hash(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "use_dense_emb": not args.no_dense,
        "datasets": args.datasets,
        "ablation": args.ablation,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved results to {args.out_dir}/meara_summary.csv")


if __name__ == "__main__":
    main()
