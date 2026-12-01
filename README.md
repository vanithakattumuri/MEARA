# MEARA: Missing-Evidence-Aware Reliable Alignment

Official implementation of **MEARA**, an unsupervised open-world entity alignment framework designed to distinguish genuine multi-attribute matches from false positives that appear strong only because contradictory attributes are missing.

## Core Design Principles
1. **One Unified Algorithm:** Identical core scoring, reliability estimation, and gating rules across all datasets (`configs/default.yaml`), with zero per-dataset tuning and zero external aligner score leakage.
2. **Controlled Evaluation:** Deterministic attribute-dropout masks (`seeds 42-51` at `20%` and `40%` missingness) shared identically across MEARA, all published baselines, and all single-factor ablations.
3. **Strict Split Hygiene:** Held-out test evaluation on split benchmarks (e.g., Walmart-Amazon) with no pooling of train/validation/test labels.
4. **Measured Efficiency:** All reported runtimes are direct wall-clock CPU measurements rather than analytical multipliers.
