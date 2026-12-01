"""Export prepared MEARA CSV benchmarks into standard KG triples (.tsv) for official external tools
(e.g., PARIS, FLORA, NALA) and evaluate their emitted predictions with measured wall-clock timing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from data.prepare_datasets import BENCHMARK_SCHEMAS, is_observed


def export_table_to_triples(df: pd.DataFrame, shared_attrs: List[str], out_tsv: Path, prefix: str) -> None:
    """Write (entity_uri, attr_uri, literal_value) triples for observed cells only (OWA)."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for row in df.itertuples(index=False):
        ent = f"{prefix}:{row.id}"
        for attr in shared_attrs:
            val = getattr(row, attr)
            if is_observed(val):
                clean = str(val).replace("\t", " ").replace("\n", " ").strip()
                lines.append(f"{ent}\tattr:{attr}\t{clean}\n")
    out_tsv.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export prepared CSV condition to OWA KG triples (.tsv).")
    parser.add_argument("--dataset", required=True, choices=list(BENCHMARK_SCHEMAS.keys()))
    parser.add_argument("--prepared-root", type=Path, default=Path("data/prepared"))
    parser.add_argument("--tag", default="miss_00_seed_0", help="Condition tag, e.g., miss_20_seed_42")
    parser.add_argument("--out-dir", type=Path, default=Path("data/kg_triples"))
    args = parser.parse_args()

    ds_dir = args.prepared_root / args.dataset
    attrs = list(BENCHMARK_SCHEMAS[args.dataset]["shared_attrs"])
    df_src = pd.read_csv(ds_dir / "source.csv")
    df_tgt = pd.read_csv(ds_dir / f"target_{args.tag}.csv")

    export_table_to_triples(df_src, attrs, args.out_dir / args.dataset / args.tag / "kg1.tsv", prefix="e1")
    export_table_to_triples(df_tgt, attrs, args.out_dir / args.dataset / args.tag / "kg2.tsv", prefix="e2")
    print(f"Exported OWA triples for {args.dataset} ({args.tag}) to {args.out_dir / args.dataset / args.tag}")


if __name__ == "__main__":
    main()
