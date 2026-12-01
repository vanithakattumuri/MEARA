"""Evaluation metrics for MEARA: ranking, 1-to-1 alignment, and open-world dangling detection."""

from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

import numpy as np


def evaluate_alignment(
    predicted_matches: List[Tuple[int, int, float]],
    rankings: Dict[int, List[Tuple[int, float]]],
    gold_pairs: Set[Tuple[int, int]],
    all_source_indices: Iterable[int],
) -> Dict[str, float]:
    """Compute ranking (MRR, H@1, H@10), 1-to-1 (P, R, F1), and dangling (P, R, F1) metrics (%)."""
    src_all = set(all_source_indices)
    gold_by_src: Dict[int, Set[int]] = {}
    for u, v in gold_pairs:
        gold_by_src.setdefault(u, set()).add(v)

    # 1. Candidate ranking metrics over matchable gold source entities
    mrr_sum, h1_sum, h10_sum = 0.0, 0.0, 0.0
    n_gold_src = max(len(gold_by_src), 1)
    for u, true_targets in gold_by_src.items():
        ranked = rankings.get(u, [])
        best_rank = None
        for rank_idx, (v, _) in enumerate(ranked, start=1):
            if v in true_targets:
                best_rank = rank_idx
                break
        if best_rank is not None:
            mrr_sum += 1.0 / best_rank
            if best_rank == 1:
                h1_sum += 1.0
            if best_rank <= 10:
                h10_sum += 1.0

    # 2. One-to-one alignment Precision / Recall / F1
    pred_pairs = {(u, v) for u, v, _ in predicted_matches}
    tp = len(pred_pairs & gold_pairs)
    prec = tp / len(pred_pairs) if pred_pairs else 0.0
    rec = tp / len(gold_pairs) if gold_pairs else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    # 3. Open-world dangling entity detection Precision / Recall / F1
    true_dangling = src_all - set(gold_by_src.keys())
    pred_matched_src = {u for u, _, _ in predicted_matches}
    pred_dangling = src_all - pred_matched_src
    if true_dangling:
        d_tp = len(pred_dangling & true_dangling)
        d_prec = d_tp / len(pred_dangling) if pred_dangling else 0.0
        d_rec = d_tp / len(true_dangling)
        d_f1 = (2.0 * d_prec * d_rec / (d_prec + d_rec)) if (d_prec + d_rec) > 0.0 else 0.0
    else:
        d_prec = d_rec = d_f1 = float("nan")

    return {
        "MRR": 100.0 * mrr_sum / n_gold_src,
        "H@1": 100.0 * h1_sum / n_gold_src,
        "H@10": 100.0 * h10_sum / n_gold_src,
        "Precision": 100.0 * prec,
        "Recall": 100.0 * rec,
        "F1": 100.0 * f1,
        "Dangling_P": 100.0 * d_prec if not np.isnan(d_prec) else float("nan"),
        "Dangling_R": 100.0 * d_rec if not np.isnan(d_rec) else float("nan"),
        "Dangling_F1": 100.0 * d_f1 if not np.isnan(d_f1) else float("nan"),
    }
