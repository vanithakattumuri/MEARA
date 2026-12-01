"""MEARA: Missing-Evidence-Aware Reliable Alignment.

Single unified, dataset-agnostic unsupervised open-world entity alignment framework.
Zero per-dataset parameter overrides, zero external aligner score leakage.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


_MISSING_TOKENS = {"", "nan", "none", "null", "?"}
_ALNUM_CODE_RE = re.compile(r"\b(?=[A-Za-z0-9\-]*[A-Za-z])(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{4,}\b")


@dataclass(frozen=True)
class MEARAConfig:
    top_k: int = 20
    alpha_emb: float = 0.45
    alpha_char: float = 0.35
    alpha_word: float = 0.20
    numeric_sigma: float = 0.22
    rare_code_max_freq: int = 4
    gamma_discount: float = 0.85
    text_word_weight: float = 0.55
    text_char_weight: float = 0.45
    pseudo_anchor_threshold: float = 0.62
    margin_floor_epsilon: float = 0.04
    sharpness_general: float = 1.5
    sharpness_high_collision: float = 2.2
    high_collision_uniqueness_cutoff: float = 0.25
    prior_lambda0: float = 0.35
    csls_neighbors_r: int = 3
    csls_beta: float = 0.06
    abstention_tau: float = 0.10
    abstention_margin: float = 0.07
    recovery_min_sim: float = 0.45
    # Controlled single-factor ablation switches
    use_dense_emb: bool = True
    use_char_sim: bool = True
    use_token_id_sim: bool = True
    use_cross_field_recovery: bool = True
    weighting_mode: str = "contrastive"  # "contrastive" | "entropy" | "uniform"
    use_bayesian_shrinkage: bool = True
    use_csls_and_gate: bool = True


def is_observed(val: object) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    return str(val).strip().lower() not in _MISSING_TOKENS


def parse_positive_float(val: object) -> Optional[float]:
    if not is_observed(val):
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    if not cleaned or cleaned in {".", "-", "-."}:
        return None
    try:
        x = float(cleaned)
        return x if x >= 0.0 else None
    except ValueError:
        return None


def extract_code_stems(text: str) -> set:
    stems = set()
    for tok in _ALNUM_CODE_RE.findall(text):
        norm = re.sub(r"[^a-z0-9]", "", tok.lower())
        if len(norm) >= 4:
            stems.add(norm[:6])
    return stems


def normalized_shannon_entropy(values: Sequence[str]) -> float:
    obs = [v for v in values if is_observed(v)]
    if len(obs) <= 1:
        return 0.0
    counts: Dict[str, int] = {}
    for v in obs:
        key = str(v).strip().lower()
        counts[key] = counts.get(key, 0) + 1
    k = len(counts)
    if k <= 1:
        return 0.0
    n = float(len(obs))
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return float(ent / math.log2(k))


def bayesian_shrinkage_score(
    weights: np.ndarray,
    obs_eff: np.ndarray,
    sims_rec: np.ndarray,
    lambda0: float,
    use_shrinkage: bool = True,
) -> float:
    """Compute S_shrink(u, v) = sum(w_a * o~_a * s~_a) / (W_obs + lambda0 * W_miss)."""
    w_obs = float(np.sum(weights * obs_eff))
    w_miss = float(np.sum(weights * (1.0 - obs_eff)))
    num = float(np.sum(weights * obs_eff * sims_rec))
    denom = w_obs + (lambda0 * w_miss if use_shrinkage else 0.0)
    if denom <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, num / denom)))


def reciprocal_open_world_gate(
    candidate_scores: Dict[int, List[Tuple[int, float]]],
    tau: float,
    use_reciprocal: bool = True,
    min_margin: float = 0.0,
) -> List[Tuple[int, int, float]]:
    """Apply open-world reciprocal top-1 uniqueness gate with score & margin abstention."""
    best_tgt_for_src: Dict[int, Tuple[int, float]] = {}
    best_src_for_tgt: Dict[int, Tuple[int, float]] = {}
    src_margins: Dict[int, float] = {}

    for u, cands in candidate_scores.items():
        if not cands:
            continue
        ranked = sorted(cands, key=lambda x: -x[1])
        v_star, s_star = ranked[0]
        s_second = ranked[1][1] if len(ranked) > 1 else 0.0
        src_margins[u] = s_star - s_second
        best_tgt_for_src[u] = (v_star, s_star)
        for v, s in cands:
            prev = best_src_for_tgt.get(v)
            if prev is None or s > prev[1]:
                best_src_for_tgt[v] = (u, s)

    matches: List[Tuple[int, int, float]] = []
    for u, (v, s) in best_tgt_for_src.items():
        if s < tau or src_margins.get(u, 0.0) < min_margin:
            continue
        if not use_reciprocal:
            matches.append((u, v, s))
        else:
            u_star, _ = best_src_for_tgt[v]
            if u_star == u:
                matches.append((u, v, s))
    return matches


class MEARAAligner:
    """Unified MEARA aligner with identical rules across all benchmarks."""

    def __init__(self, config: Optional[MEARAConfig] = None, dense_encoder=None):
        self.cfg = config or MEARAConfig()
        self.dense_encoder = dense_encoder

    def _is_numeric_col(self, s1: pd.Series, s2: pd.Series) -> bool:
        vals = [v for v in list(s1) + list(s2) if is_observed(v)]
        if not vals:
            return False
        parsed = sum(parse_positive_float(v) is not None for v in vals)
        return (parsed / len(vals)) >= 0.85

    def _is_high_collision(self, s1: pd.Series, s2: pd.Series, is_num: bool) -> bool:
        if is_num:
            return True
        vals = [str(v).strip().lower() for v in list(s1) + list(s2) if is_observed(v)]
        if not vals:
            return False
        uniqueness = len(set(vals)) / len(vals)
        return uniqueness < self.cfg.high_collision_uniqueness_cutoff

    def _tfidf_cosine_rows(
        self, texts_a: List[str], texts_b: List[str], analyzer: str, ngram_range: Tuple[int, int]
    ):
        corpus = texts_a + texts_b
        if not any(t.strip() for t in corpus):
            return None, None
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=True)
        try:
            mat = vec.fit_transform(corpus)
        except ValueError:
            return None, None
        return mat[: len(texts_a)], mat[len(texts_a) :]

    def align(
        self,
        df_src: pd.DataFrame,
        df_tgt: pd.DataFrame,
        shared_attrs: List[str],
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        n1, n2, m = len(df_src), len(df_tgt), len(shared_attrs)
        cfg = self.cfg

        # 1. Serialized entity text & rare alphanumeric codes
        src_texts = [
            " ".join(str(df_src.at[i, a]) for a in shared_attrs if is_observed(df_src.at[i, a]))
            for i in range(n1)
        ]
        tgt_texts = [
            " ".join(str(df_tgt.at[j, a]) for a in shared_attrs if is_observed(df_tgt.at[j, a]))
            for j in range(n2)
        ]

        src_codes = [extract_code_stems(t) for t in src_texts]
        tgt_codes = [extract_code_stems(t) for t in tgt_texts]
        tgt_code_freq: Dict[str, int] = {}
        for cset in tgt_codes:
            for c in cset:
                tgt_code_freq[c] = tgt_code_freq.get(c, 0) + 1

        # 2. Top-k candidate blocking via combined word + char TF-IDF on serialized text
        w_src, w_tgt = self._tfidf_cosine_rows(src_texts, tgt_texts, "word", (1, 2))
        c_src, c_tgt = self._tfidf_cosine_rows(src_texts, tgt_texts, "char_wb", (2, 4))

        sim_word_full = (w_src @ w_tgt.T).toarray() if w_src is not None else np.zeros((n1, n2))
        sim_char_full = (c_src @ c_tgt.T).toarray() if c_src is not None else np.zeros((n1, n2))
        s_text_mat = cfg.text_word_weight * sim_word_full + cfg.text_char_weight * sim_char_full

        k_eff = min(cfg.top_k, n2)
        cand_lists: Dict[int, List[int]] = {}
        for u in range(n1):
            top_idx = np.argpartition(-s_text_mat[u], k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(-s_text_mat[u, top_idx])]
            cand_lists[u] = [int(v) for v in top_idx]

        # 3. Per-attribute representations, entropy, and numeric/collision flags
        attr_numeric = [self._is_numeric_col(df_src[a], df_tgt[a]) for a in shared_attrs]
        attr_high_col = [
            self._is_high_collision(df_src[a], df_tgt[a], attr_numeric[idx])
            for idx, a in enumerate(shared_attrs)
        ]
        h_entropy = np.array(
            [
                0.5 * (normalized_shannon_entropy(df_src[a]) + normalized_shannon_entropy(df_tgt[a]))
                for a in shared_attrs
            ],
            dtype=float,
        )

        # Precompute per-attribute TF-IDF / dense similarity matrices
        attr_word_mats, attr_char_mats, attr_emb_mats = [], [], []
        for idx, a in enumerate(shared_attrs):
            if attr_numeric[idx]:
                attr_word_mats.append(None)
                attr_char_mats.append(None)
                attr_emb_mats.append(None)
                continue
            s_vals = [str(v) if is_observed(v) else "" for v in df_src[a]]
            t_vals = [str(v) if is_observed(v) else "" for v in df_tgt[a]]
            aw_s, aw_t = self._tfidf_cosine_rows(s_vals, t_vals, "word", (1, 2))
            ac_s, ac_t = self._tfidf_cosine_rows(s_vals, t_vals, "char_wb", (2, 4))
            attr_word_mats.append((aw_s, aw_t))
            attr_char_mats.append((ac_s, ac_t))
            if cfg.use_dense_emb and self.dense_encoder is not None:
                uniq_vals = sorted({v for v in (s_vals + t_vals) if v})
                if uniq_vals:
                    u_emb = self.dense_encoder.encode(uniq_vals, normalize_embeddings=True, show_progress_bar=False)
                    if len(uniq_vals) >= 4:
                        u_emb = u_emb - np.mean(u_emb, axis=0, keepdims=True)
                        norms = np.linalg.norm(u_emb, axis=1, keepdims=True)
                        u_emb = u_emb / np.maximum(norms, 1e-12)
                    dim = u_emb.shape[1]
                    emb_map = {txt: u_emb[k] for k, txt in enumerate(uniq_vals)}
                    zero_vec = np.zeros(dim, dtype=u_emb.dtype)
                    e_s = np.vstack([emb_map.get(v, zero_vec) for v in s_vals])
                    e_t = np.vstack([emb_map.get(v, zero_vec) for v in t_vals])
                    attr_emb_mats.append((e_s, e_t))
                else:
                    attr_emb_mats.append(None)
            else:
                attr_emb_mats.append(None)

        # 4. Pairwise multi-view similarity + cross-field evidence recovery over N_k(u)
        pair_s_rec: Dict[Tuple[int, int], np.ndarray] = {}
        pair_o_eff: Dict[Tuple[int, int], np.ndarray] = {}
        pair_b_code: Dict[Tuple[int, int], float] = {}
        pair_s0: Dict[int, List[Tuple[int, float]]] = {}

        for u, cands in cand_lists.items():
            pair_s0[u] = []
            for v in cands:
                s_rec = np.zeros(m, dtype=float)
                o_eff = np.zeros(m, dtype=float)
                s_txt = float(s_text_mat[u, v])
                tgt_has_text = bool(tgt_texts[v].strip())

                shared_rare = any(
                    1 <= tgt_code_freq.get(c, 0) <= cfg.rare_code_max_freq
                    for c in (src_codes[u] & tgt_codes[v])
                )
                b_code = 1.0 if (cfg.use_token_id_sim and shared_rare) else 0.0
                pair_b_code[(u, v)] = b_code

                for idx, a in enumerate(shared_attrs):
                    obs_u = is_observed(df_src.at[u, a])
                    obs_v = is_observed(df_tgt.at[v, a])
                    if obs_u and obs_v:
                        o_eff[idx] = 1.0
                        if attr_numeric[idx]:
                            pu = parse_positive_float(df_src.at[u, a])
                            pv = parse_positive_float(df_tgt.at[v, a])
                            if pu is not None and pv is not None:
                                s_rec[idx] = math.exp(
                                    -abs(math.log1p(pu) - math.log1p(pv)) / cfg.numeric_sigma
                                )
                        else:
                            parts, wts = [], []
                            if attr_emb_mats[idx] is not None:
                                e_s, e_t = attr_emb_mats[idx]
                                parts.append(max(0.0, float(np.dot(e_s[u], e_t[v]))))
                                wts.append(cfg.alpha_emb)
                            if cfg.use_char_sim and attr_char_mats[idx][0] is not None:
                                ac_s, ac_t = attr_char_mats[idx]
                                parts.append(float((ac_s[u] @ ac_t[v].T).toarray()[0, 0]))
                                wts.append(cfg.alpha_char)
                            if cfg.use_token_id_sim and attr_word_mats[idx][0] is not None:
                                aw_s, aw_t = attr_word_mats[idx]
                                parts.append(float((aw_s[u] @ aw_t[v].T).toarray()[0, 0]))
                                wts.append(cfg.alpha_word)
                            s_rec[idx] = (
                                float(sum(p * w for p, w in zip(parts, wts)) / sum(wts))
                                if wts
                                else 0.0
                            )
                    elif (
                        cfg.use_cross_field_recovery
                        and tgt_has_text
                        and obs_u
                        and s_txt >= cfg.recovery_min_sim
                    ):
                        s_rec[idx] = s_txt
                        o_eff[idx] = cfg.gamma_discount

                pair_s_rec[(u, v)] = s_rec
                pair_o_eff[(u, v)] = o_eff
                obs_mask = o_eff > 0.0
                s0_val = float(np.mean(s_rec[obs_mask])) if np.any(obs_mask) else 0.0
                pair_s0[u].append((v, s0_val))

        # 5. Self-supervised contrastive attribute reliability estimation
        if cfg.weighting_mode == "uniform":
            weights = np.ones(m, dtype=float)
        elif cfg.weighting_mode == "entropy":
            denom = float(np.max(h_entropy)) if np.max(h_entropy) > 1e-12 else 1.0
            weights = np.maximum(h_entropy / denom, cfg.margin_floor_epsilon)
        else:
            pos_pairs = reciprocal_open_world_gate(
                pair_s0, tau=cfg.pseudo_anchor_threshold, use_reciprocal=True
            )
            neg_pairs: List[Tuple[int, int]] = []
            for u, v_pos, _ in pos_pairs:
                for v_cand, _ in sorted(pair_s0[u], key=lambda x: -x[1]):
                    if v_cand != v_pos:
                        neg_pairs.append((u, v_cand))
                        break

            raw_w = np.zeros(m, dtype=float)
            for idx in range(m):
                pos_vals = [
                    pair_s_rec[(u, v)][idx]
                    for u, v, _ in pos_pairs
                    if pair_o_eff[(u, v)][idx] > 0.0
                ]
                neg_vals = [
                    pair_s_rec[(u, v)][idx]
                    for u, v in neg_pairs
                    if pair_o_eff[(u, v)][idx] > 0.0
                ]
                mu_pos = float(np.mean(pos_vals)) if pos_vals else 0.5
                mu_neg = float(np.mean(neg_vals)) if neg_vals else 0.0
                d_a = max(mu_pos - mu_neg, cfg.margin_floor_epsilon)
                p_a = cfg.sharpness_high_collision if attr_high_col[idx] else cfg.sharpness_general
                raw_w[idx] = max(h_entropy[idx], cfg.margin_floor_epsilon) * (d_a ** p_a)

            max_w = float(np.max(raw_w)) if np.max(raw_w) > 1e-12 else 1.0
            weights = raw_w / max_w

        # 6. Bayesian evidence-shrinkage, fusion, CSLS hubness attenuation, and reciprocal gate
        fused_by_src: Dict[int, List[Tuple[int, float]]] = {}
        incoming_by_tgt: Dict[int, List[float]] = {v: [] for v in range(n2)}

        for u, cands in cand_lists.items():
            fused_by_src[u] = []
            for v in cands:
                s_shrink = bayesian_shrinkage_score(
                    weights=weights,
                    obs_eff=pair_o_eff[(u, v)],
                    sims_rec=pair_s_rec[(u, v)],
                    lambda0=cfg.prior_lambda0,
                    use_shrinkage=cfg.use_bayesian_shrinkage,
                )
                s_fuse = min(
                    1.0,
                    0.84 * s_shrink
                    + 0.16 * float(s_text_mat[u, v])
                    + 0.08 * pair_b_code[(u, v)],
                )
                fused_by_src[u].append((v, s_fuse))
                incoming_by_tgt[v].append(s_fuse)

        hub_scores = np.zeros(n2, dtype=float)
        if cfg.use_csls_and_gate:
            for v, vals in incoming_by_tgt.items():
                if len(vals) >= 2:
                    top_sorted = sorted(vals, reverse=True)
                    window = top_sorted[1 : 1 + cfg.csls_neighbors_r]
                    hub_scores[v] = float(np.mean(window))

        final_scores: Dict[int, List[Tuple[int, float]]] = {}
        for u, cands in fused_by_src.items():
            scored = [
                (v, max(0.0, s_fuse - (cfg.csls_beta * hub_scores[v] if cfg.use_csls_and_gate else 0.0)))
                for v, s_fuse in cands
            ]
            scored.sort(key=lambda x: -x[1])
            final_scores[u] = scored

        if cfg.use_csls_and_gate:
            s2_vals = [cands[1][1] for cands in final_scores.values() if len(cands) > 1]
            tau_eff = (
                max(cfg.abstention_tau, float(np.percentile(s2_vals, 75)))
                if len(s2_vals) >= 10
                else cfg.abstention_tau
            )
            margin_eff = cfg.abstention_margin if len(s2_vals) >= 10 else 0.0
        else:
            tau_eff = cfg.abstention_tau
            margin_eff = 0.0
        matches = reciprocal_open_world_gate(
            final_scores,
            tau=tau_eff,
            use_reciprocal=cfg.use_csls_and_gate,
            min_margin=margin_eff,
        )

        elapsed_sec = time.perf_counter() - t0
        return {
            "matches": matches,
            "rankings": final_scores,
            "weights": {a: round(float(weights[i]), 4) for i, a in enumerate(shared_attrs)},
            "runtime_sec": elapsed_sec,
        }
