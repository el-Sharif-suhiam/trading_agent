# Feature Schema & Interface Contract v2 (Phase: engineering repair)

Orchestrator-defined contract. ALL agents implement against this. Any deviation
must be approved by the orchestrator BEFORE implementation.

## 1. Feature schema (SCHEMA_VERSION = 2)

- Base causal features: 92 (FeatureEngine.transform — UNCHANGED math).
- XGBoost features: EXACTLY 2, replacing the old 3:
  - `xgb_dir_24` — P(close[t+24] > close[t]), float32 in [0,1].
  - `xgb_vol_24` — P(forward realized volatility > threshold), where forward
    realized vol(t) = std of the 24 hourly log-returns AFTER t
    (returns t+1..t+24). Threshold derived ONLY from fold-eligible training
    targets. NO `xgb_edge` (was 2*dir-1, redundant — removed).
- Total market features: 94. Observation = market(94) + portfolio-state(5) = 99 columns.
- Portfolio-state columns are ALWAYS the LAST 5 columns of every obs row:
  [position*2-1, tanh(pnl*5), dd*10, timefrac*2-1, frame(0=fine,1=coarse)].

## 2. Schema artifact — `data/processed/feature_schema.json`

```json
{
  "schema_version": 2,
  "feature_names": [ ... 94 ordered names ... ],
  "market_feature_count": 94,
  "portfolio_state_count": 5,
  "state_dim": 99,
  "xgb": {"features": ["xgb_dir_24","xgb_vol_24"], "horizon": 24,
           "fold_hours": 720, "artifact": "xgb_global.joblib",
           "artifact_id": "<sha1 of metadata>"},
  "scaler": {"n_features": 94},
  "assets": [{"symbol": "BTC/USDT", "splits": {"train": [0, N1], ...},
              "xgb_valid_idx": <first row index with valid xgb preds>}],
  "created_utc": "...",
  "package_versions": {"xgboost": "...", "pandas": "...", "numpy": "..."}
}
```

## 3. Global XGBoost model (one ensemble for ALL assets)

- ONE global model pooled across training assets (per-asset models REMOVED).
  Rationale: one shared agent; kills the arbitrary first-model/zero fallback.
- **Purged walk-forward**: folds aligned on GLOBAL wall-clock time, fold length
  `xgb_fold_hours` (720). Fold F covers timestamps [F_start, F_start+720h).
  Fold model trains on pooled samples from ALL training assets where
  `t + HORIZON < F_start` (label fully matured STRICTLY before fold start —
  index-safe: label_end_index = t_index + HORIZON; eligible iff
  label_end_ts < F_start_ts). It predicts ALL training rows of all assets in F.
- Warm-up: folds begin once >= `xgb_min_history` (2000) eligible samples exist
  pooled. Rows before the asset's first fold prediction are INVALID:
  recorded as `xgb_valid_idx` per asset. Scaler fits ONLY on train rows
  >= xgb_valid_idx. PPO sampling (dataset.sample) starts episodes at
  max(start + weekly_margin(1344), xgb_valid_idx).
- Final artifact: refit on ALL train rows with matured labels
  (label_end < train_end − HORIZON). This single artifact serves
  validation/test/unseen/live. Saved `data/processed/xgb_global.joblib`
  containing (dir_model, vol_model, metadata{seed, params, horizon,
  threshold, n_rows, time_bounds, feature_names, schema_version}).
- Deterministic: explicit seed, n_jobs from config, tree_method hist.
- Missing/incompatible artifact = HARD ERROR everywhere (no zeros fallback):
  dataset build aborts; pipeline raises `FeatureSchemaError`; paper trader
  blocks the asset at startup.

## 4. Dataset build (two-stage) — `src/dataset.py`

- Stage A (training assets): load+sort+dedup → causal features → chronological
  70/15/15 split → purged walk-forward OOF xgb preds on train rows → fit final
  artifact on eligible train rows → predict val+test rows with final artifact →
  scaler fit on train rows >= xgb_valid_idx only → transform all → manifests
  (train/validation/test + xgb_valid_idx column) + feature_schema.json.
- Stage B (unseen): same base features → SAME frozen global artifact → same
  scaler → unseen manifest. `xgb_valid_idx` = first row STRICTLY after the
  artifact's `max_label_end_ts` (derived per asset, NEVER 0 — contract v2
  section 10). Missing cutoff (legacy artifact) → hard error.
- Rebuild must be deterministic given same raw data + config seed
  (manifests: all content columns; `built_utc` is wall-clock bookkeeping).

## 5. Checkpoint metadata (ckpt.py + trainer.py)

New checkpoint keys: `feature_schema_version`, `feature_names` (list),
`market_feature_count`, `portfolio_state_count`, `state_dim`, `arch_version`,
`xgb_artifact_id`. `load_state_compat(model, state, expect_state_dim=None)`
validates dimensions and raises an informative error (expected vs got) on
mismatch. All loaders (trainer/evaluate/backtest/paper_trader) validate.
Old checkpoints (95 features) load ONLY where dimensions match; a mismatch
produces a clear diagnostic — never a raw torch tensor error.

**Resume-time artifact continuity (added 2026-12-28)**: the trainer stamps the
CURRENT `feature_schema.json → xgb.artifact_id` into every save, and on resume
compares the checkpoint's `xgb_artifact_id` with the current one. A mismatch
prints a loud `[compat] XGB ARTIFACT MISMATCH` warning (ids + the measured
input shift) but PROCEEDS — weights are dimension-compatible; the two xgb
feature columns shift distribution and the model re-adapts. A checkpoint id
with no schema-side id prints "cannot verify artifact continuity". Neither
case is silent; neither is a hard error. Measured for the 2026-12-28 rebuild
(old 47a4934bf8… → new 114326d2e2…): corr 0.88 (dir) / 0.94–0.98 (vol),
mean|Δ| ≈ 0.08 dir / 0.05 vol prob units, scaler essentially unchanged
(`reports/pretraining_validation/B_xgb_artifact_comparison.md`).

## 6. Distillation mapping (distill.py)

- Student obs row = [94 market | 5 state]; teacher expects [92 market | 5 state].
- Teacher obs = concat(student_obs[..., :teacher_market_count],
  student_obs[..., -5:], dim=-1) — NEVER a prefix slice through the state cols.
- Teacher architecture reconstructed STRICTLY from the checkpoint's own config;
  strict state-dict load; no silent key dropping.

## 7. Incremental live pipeline (pipeline.py)

- `warm_start(symbol, raw_df)`: ONE batch transform; keep raw buffer
  (last 4096 rows) + scaled cache + state.
- `append(symbol, raw_row)`: IDEMPOTENT — duplicate timestamp => no-op return;
  out-of-order => rejected (raise) or safely ignored (caller-visible result);
  new candle => compute ONE feature row incrementally (buffer-based; EWM tail
  error < 1e-9 vs batch at buffer=4096, documented tolerance 1e-6), xgb predict
  that row, scale, append. Exposes the last scaled row + close for LiveEnv.
- Must fail fast on missing xgb artifact / schema mismatch (FeatureSchemaError).
- Batch-vs-incremental equality tests REQUIRED (every column, long histories,
  multiple appends, xgb equivalence).

## 8. Paper trader & safety (paper_trader.py, live_env.py, safety.py)

- Catch-up: for EVERY new closed candle in chronological order:
  pipeline.append → env.append → (observe + model forward to advance hidden
  state, NO execution, NO account mutation). Then ONE decision on the latest
  candle → safety → execute → persist. Latest candle never processed twice.
- Daily loss: per-account `day_start_equity` at UTC day boundary; persisted in
  state.json; restored on restart; rollover handled; daily_ret computed from
  real marked-to-market equity.
- Stale data: age = now − (candle_open_ts + timeframe); passed to safety; stale
  => no new order (hold). CCXT OHLCV timestamps are candle OPEN times.
- Order cap: NO cold-start bypass. If target exceeds cap, step toward it:
  `executed_target = cur + clip(target-cur, -max_step, +max_step)` where
  max_step = max_order_fraction (so oversized targets converge over cycles
  without ever placing an over-cap order).
- safety.validate: fail-closed on invalid inputs (NaN/negative/None).
- Live execution stays DISABLED (enable_live=False); document remaining work.

## 9. Config (config/default.json) — new keys

```json
"xgb_enabled": true, "xgb_horizon": 24, "xgb_n_estimators": 300,
"xgb_max_depth": 4, "xgb_learning_rate": 0.05, "xgb_n_jobs": 4,
"xgb_random_seed": 42, "xgb_fold_hours": 720, "xgb_min_history": 2000,
"xgb_max_train_rows": 150000
```

## 10. Temporal validity (contract v2 section 3.1 — max_label_end_ts)

> Added 2026-12-27 (Agent A) after confirmed cross-asset temporal leakage:
> the final artifact's training data reached up to `min_train_end` while
> unseen manifests recorded `xgb_valid_idx = 0` — unseen rows from 2020
> through the cutoff were scored by a model containing other assets' data
> up to that same wall-clock time.

- **Artifacts must carry `max_label_end_ts`**: the maximum `label_end_ts`
  over the rows ACTUALLY included in the final refit (computed by
  `fit_global_walkforward` from the fitting data — never a manual constant;
  also carries `train_start_ts`, `train_cutoff_ts`, `training_assets`,
  `target_definitions`, `purge_rule`, `training_config_fingerprint` =
  `generation_id`).
- **Unseen evaluation is valid ONLY strictly AFTER `max_label_end_ts`**:
  per unseen asset, `xgb_valid_idx` = first row index whose datetime is
  strictly after the cutoff (`derive_unseen_valid_idx`). Rows before it are
  excluded (`excluded_rows` in the manifest). No relaxation of the cutoff;
  an asset with no row after the cutoff raises a loud error.
- **Legacy artifacts without a cutoff → unseen evaluation UNAVAILABLE**:
  `load_global_artifact(path)` (default `require_cutoff=True`) REJECTS
  them; `load_global_artifact(path, require_cutoff=False)` is the EXPLICIT
  compatibility path returning `max_label_end_ts = None` — callers feeding
  unseen generation must treat `cutoff=None` as unavailable and FAIL
  LOUDLY, never silently assume 0 or the beginning of time.
- **Manifest fields (every split)**: `symbol, file, start_idx, end_idx,
  xgb_valid_idx, xgb_artifact_id, xgb_cutoff_ts, valid_start_ts,
  valid_end_ts, excluded_rows, valid_rows, feature_schema_version,
  built_utc`. `built_utc` is the only non-deterministic column; all other
  columns are byte-identical across rebuilds.
- The scaler path is unchanged: fit on train rows `>= xgb_valid_idx` only.

## 11. Test ownership (no overlaps)

- A: tests/test_xgb_temporal.py, tests/test_xgb_causal_unseen.py
- B: tests/test_dataset_schema.py, tests/test_pipeline_incremental.py
- C: tests/test_distill_compat.py
- D: tests/test_safety_runtime.py
- Orchestrator: integration smoke tests + full suite + final commit.
