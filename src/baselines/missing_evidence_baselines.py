"""Controlled missing-evidence aggregation baselines sharing MEARA's exact inputs.

Includes mathematically exact MAR (Observed-Only), MAD (Missing-as-Disagreement / Zero),
and Unsupervised Fellegi-Sunter EM (log-likelihood ratio weights) under identical blocking.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.model.meara import MEARAAligner, MEARAConfig, is_observed, reciprocal_open_world_gate


def run_mar_baseline(
    df_src: pd.DataFrame,
    df_tgt: pd.DataFrame,
    shared_attrs: List[str],
    base_cfg: MEARAConfig,
    dense_encoder=None,
) -> Dict[str, object]:
    """MAR (Observed-Only Normalization): uniform weights, no cross-field recovery, no shrinkage."""
    cfg = dataclasses.replace(
        base_cfg,
        use_cross_field_recovery=False,
        weighting_mode="uniform",
        use_bayesian_shrinkage=False,
    )
    return MEARAAligner(cfg, dense_encoder=dense_encoder).align(df_src, df_tgt, shared_attrs)


def run_mad_baseline(
    df_src: pd.DataFrame,
    df_tgt: pd.DataFrame,
    shared_attrs: List[str],
    base_cfg: MEARAConfig,
    dense_encoder=None,
) -> Dict[str, object]:
    """MAD (Missing-as-Disagreement): treats missing attributes as similarity 0 (lambda0 = 1.0)."""
    cfg = dataclasses.replace(
        base_cfg,
        use_cross_field_recovery=False,
        weighting_mode="uniform",
        use_bayesian_shrinkage=True,
        prior_lambda0=1.0,
    )
    return MEARAAligner(cfg, dense_encoder=dense_encoder).align(df_src, df_tgt, shared_attrs)


def run_fellegi_sunter_em(
    pair_sims: Dict[Tuple[int, int], np.ndarray],
    pair_obs: Dict[Tuple[int, int], np.ndarray],
    agree_threshold: float = 0.75,
    mode: str = "MAR",
    max_iter: int = 25,
    tau: float = 0.10,
) -> Dict[str, object]:
    """Classic unsupervised Fellegi-Sunter EM model under MAR or MAD missingness handling."""
    t0 = time.perf_counter()
    pairs = list(pair_sims.keys())
    if not pairs:
        return {"matches": [], "rankings": {}, "runtime_sec": 0.0}

    m_attrs = len(pair_sims[pairs[0]])
    n_pairs = len(pairs)

    agree = np.zeros((n_pairs, m_attrs), dtype=float)
    obs = np.zeros((n_pairs, m_attrs), dtype=float)
    for i, p in enumerate(pairs):
        obs[i] = (pair_obs[p] > 0.0).astype(float)
        agree[i] = (pair_sims[p] >= agree_threshold).astype(float)
        if mode == "MAD":
            obs[i] = 1.0  # Missing treated as observed disagreement (agree=0)

    # EM initialization
    pi = 0.05
    m_prob = np.full(m_attrs, 0.85)
    u_prob = np.full(m_attrs, 0.10)
    eps = 1e-6

    for _ in range(max_iter):
        log_pm = np.zeros(n_pairs)
        log_pu = np.zeros(n_pairs)
        for j in range(m_attrs):
            oj = obs[:, j]
            aj = agree[:, j]
            log_pm += oj * (aj * math.log(m_prob[j] + eps) + (1 - aj) * math.log(1 - m_prob[j] + eps))
            log_pu += oj * (aj * math.log(u_prob[j] + eps) + (1 - aj) * math.log(1 - u_prob[j] + eps))

        log_num = math.log(pi + eps) + log_pm
        log_den = np.logaddexp(log_num, math.log(1 - pi + eps) + log_pu)
        gamma = np.exp(log_num - log_den)

        pi = float(np.clip(np.mean(gamma), 1e-4, 0.5))
        for j in range(m_attrs):
            oj = obs[:, j]
            m_prob[j] = float(np.clip(np.sum(gamma * oj * agree[:, j]) / (np.sum(gamma * oj) + eps), 0.05, 0.99))
            u_prob[j] = float(np.clip(np.sum((1 - gamma) * oj * agree[:, j]) / (np.sum((1 - gamma) * oj) + eps), 0.001, 0.95))

    # Final posterior probabilities per candidate pair
    scores_by_src: Dict[int, List[Tuple[int, float]]] = {}
    for i, (u, v) in enumerate(pairs):
        scores_by_src.setdefault(u, []).append((v, float(gamma[i])))
    for u in scores_by_src:
        scores_by_src[u].sort(key=lambda x: -x[1])

    s2_vals = [
        sorted(cands, key=lambda x: -x[1])[1][1]
        for cands in scores_by_src.values()
        if len(cands) > 1
    ]
    tau_eff = max(tau, float(np.percentile(s2_vals, 75))) if len(s2_vals) >= 10 else tau
    margin_eff = 0.07 if len(s2_vals) >= 10 else 0.0
    matches = reciprocal_open_world_gate(
        scores_by_src, tau=tau_eff, use_reciprocal=True, min_margin=margin_eff
    )
    return {
        "matches": matches,
        "rankings": scores_by_src,
        "runtime_sec": time.perf_counter() - t0,
    }
