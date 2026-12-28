# Agent B — XGBoost artifact old-vs-new comparison + compatibility policy
Date: 2026-12-28 | CPU-only | Artifacts: old 47a4934b… (data/processed_v2_pre_rebuild) vs new 114326d2… (data/processed_v2)

## 1. Identity & provenance
- Both: schema_version 2, horizon 24, fold_hours 720, seed 42, same params, same 92 input feature names, 6 final models (dir+vol per fold-group).
- Old: 58 folds, cutoff 2024-10-12 (ALGO-bound, pre-refresh data), created 2026-12-26.
- New: 59 folds, `max_label_end_ts=2024-11-22 10:00` (moved by the +1391 candles/asset refresh), plus NEW metadata keys: generation_id, train_cutoff_ts, max_label_end_ts, purge_rule, target_definitions, training_config_fingerprint.
- latest.pt carries xgb_artifact_id=47a4934b… (trained on OLD artifact features); current dataset is 114326d2….

## 2. Identical-input output comparison (BTC + SOL, all rows of new build)
| column      | corr(old,new) | meanAbsDiff | maxAbsDiff | signAgree(dir: p>0.5) |
|-------------|---------------|-------------|------------|-----------------------|
| xgb_dir_24  | 0.876–0.888   | ~0.079      | ~0.54      | 81–83%                |
| xgb_vol_24  | 0.935–0.980   | ~0.05       | ~0.54      | 94–95%                |
- Statistical equivalence: dir AUC (in-sample BTC) old 0.5489 vs new 0.5482; vol AUC old 0.7092 vs new 0.7104. Same models, one extra fold + refreshed tail data.
- In scaler units the dir column shifts ~0.85σ mean-abs per row — bounded, consistent, only 2 of 94 features.

## 3. xgb_vol_24 semantics — the Variant A/B question RESOLVED empirically
Decisive test (BTC, rows with matured labels): OLD artifact's vol model scores
- AUC **0.709** vs target `fwd_vol > threshold` (forward realized vol std — CORRECT semantics), corr(p, fwd_vol) = +0.42;
- AUC **0.528** vs |forward move| > median (the feared stale semantics), corr = +0.09 (≈ random).
→ The old vol model was ALREADY calibrated to forward realized volatility. The
"old xgb_vol meant |forward move|" concern is **refuted at the artifact level**.
**Variant A (keep migrated weights in latest.pt) is the correct default**; the
Variant B ablation (`migrate.py --reset-feature xgb_vol_24`) is unnecessary for
correctness — retained only as an optional experiment. No re-migration needed.

## 4. Scaler stability across the rebuild
94 features: mean maxAbsDiff 0.092, scale maxAbsDiff 0.94 — worst case is ONE
feature (`ll_lh_proxy`, scale 70.04 → 69.10 = 1.3% relative). The two xgb
columns: mean shift < 0.003, scale shift < 0.002. **No material input-distribution
shift from the scaler; the only real shift is the artifact swap itself (§2).**

## 5. Compatibility policy — GAP FIXED (warning, not error)
Gap confirmed: trainer._load_checkpoint validated state_dim/schema but never
compared the checkpoint's xgb_artifact_id with the current feature_schema.json —
a resume onto a rebuilt dataset was silent.
Fix (src/trainer.py): on resume, compare ck["xgb_artifact_id"] vs
_xgb_artifact_id(cfg, processed_dir):
- mismatch → loud `[compat] XGB ARTIFACT MISMATCH` warning incl. both ids and
  the measured shift; resume proceeds (weights compatible — hard error would
  block the owner's planned continuation for a bounded, documented shift);
- checkpoint id present but schema has none → "cannot verify artifact continuity";
- match → silent.
Test: tests/test_trainer_resume_integrity.py::test_resume_warns_loudly_on_xgb_artifact_mismatch
(mismatch warns, match silent, missing-id notices). Suite: 177 passed.
