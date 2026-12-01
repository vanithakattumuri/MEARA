"""Unit tests verifying MEARA's mathematical properties and running-example behavior."""

import numpy as np
import pandas as pd

from src.model.meara import (
    MEARAAligner,
    MEARAConfig,
    bayesian_shrinkage_score,
    reciprocal_open_world_gate,
)


def test_shrinkage_boundedness_and_monotonicity():
    weights = np.array([1.00, 0.85, 0.35, 0.25, 0.05])
    # Full match (u1, v1) vs incomplete impostor (u1, v2)
    o_v1 = np.array([0.85, 1.0, 1.0, 1.0, 1.0])
    s_v1 = np.array([0.731, 0.80, 1.00, 0.91, 1.00])

    o_v2 = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    s_v2 = np.array([0.0, 0.0, 1.00, 1.00, 0.0])

    # Without shrinkage (observed-only), incomplete non-match v2 traps at 1.000
    s_obs_v2 = bayesian_shrinkage_score(weights, o_v2, s_v2, lambda0=0.25, use_shrinkage=False)
    assert abs(s_obs_v2 - 1.0) < 1e-9

    # With Bayesian shrinkage (lambda0 = 0.25), v2 drops strictly below v1
    s_shr_v1 = bayesian_shrinkage_score(weights, o_v1, s_v1, lambda0=0.25, use_shrinkage=True)
    s_shr_v2 = bayesian_shrinkage_score(weights, o_v2, s_v2, lambda0=0.25, use_shrinkage=True)
    assert 0.0 <= s_shr_v2 < s_shr_v1 <= 1.0
    assert abs(s_shr_v2 - (0.60 / (0.60 + 0.25 * 1.90))) < 1e-6


def test_reciprocal_gate_injectivity_and_dangling():
    scores = {
        0: [(0, 0.896), (1, 0.469)],  # u1 prefers v1
        1: [(0, 0.350), (1, 0.050)],  # dangling u2 also points to v1 (blocked) and v2 (< tau)
    }
    matches = reciprocal_open_world_gate(scores, tau=0.10, use_reciprocal=True)
    assert len(matches) == 1
    assert matches[0][0] == 0 and matches[0][1] == 0


def test_end_to_end_meara_without_dense_encoder():
    df_src = pd.DataFrame(
        [
            {"id": 0, "title": "Sony Bravia 40", "code": "KDL-40V", "price": "500", "brand": "Sony Corp.", "category": "Television"},
            {"id": 1, "title": "Wall Mount Bracket", "code": "WM-99", "price": "40", "brand": "Generic", "category": "Accessory"},
        ]
    )
    df_tgt = pd.DataFrame(
        [
            {"id": 0, "title": "Sony KDL40VB", "code": "?", "price": "490", "brand": "Sony Corp.", "category": "Television"},
            {"id": 1, "title": "?", "code": "?", "price": "500", "brand": "Sony Corp.", "category": "?"},
        ]
    )
    aligner = MEARAAligner(MEARAConfig(use_dense_emb=False))
    res = aligner.align(df_src, df_tgt, ["title", "code", "price", "brand", "category"])
    matched_pairs = {(u, v) for u, v, _ in res["matches"]}
    assert (0, 0) in matched_pairs
    assert (0, 1) not in matched_pairs
    assert all(u != 1 for u, _ in matched_pairs)
