# NEXT_TRAINING_READINESS.md — Operational guide for the next training session

> Written 2026-12-28 by the QA/readiness agent (Agent E); updated same day by the
> final pre-training validation pass (rebuild + resume verification completed —
> see §2 and `reports/pretraining_validation/`).
> Binding references: `docs/CONTRACT_v2.md`, `AGENTS.md` (section 0 sacred rules).

## 0. TL;DR — current state and the two remaining pre-conditions

DONE (verified, not assumed):

1. ✅ **Dataset rebuilt** — `data/processed_v2` now carries the cutoff-bearing
   artifact (`xgb_artifact_id=114326d2e2…`, `max_label_end_ts=2024-11-22 10:00`,
   59 folds) on raw data refreshed to 2026-12-27 22:00 UTC. Legacy-artifact
   fail-closed behavior no longer triggers; LivePipeline constructs.
2. ✅ **Resume semantics verified on the REAL checkpoint** — dry-run resume of
   `models/latest.pt` loads at update 40000; with the current config it raises
   the loud `RuntimeError: Nothing to train` (proving precondition below is
   real); with `train_more_updates` it trains (smoke: update 40001 executed,
   healthy kl/ent, clean budget stop, new save carries RNG + the new artifact id).
3. ✅ **XGB artifact swap quantified** — old→new on identical inputs: corr 0.88
   (dir) / 0.94–0.98 (vol), mean|Δ| ≈ 0.08 dir / 0.05 vol prob units; scaler
   essentially unchanged; old artifact's vol semantics were ALREADY forward
   realized vol (Variant B ablation unnecessary). Resume now WARNS loudly on
   artifact mismatch (no longer silent).
4. ✅ **Tests green** — 178 passed (2026-12-28, includes the new
   advantage-decomposition and artifact-mismatch tests).
5. ✅ **Raw-data freshness contradiction resolved** — all 20 raw CSVs verified
   to end 2026-12-27 22:00 UTC (the earlier "2026-10-30" tail reading was
   pre-refresh state).

REMAINING before launch:

1. **Set `train_more_updates` in config** — `latest.pt` sits exactly at
   `cfg["updates"]=40000`; a plain resume raises the loud `RuntimeError`.
   Exact value and rationale in §4 (`"train_more_updates": 8000`).
2. **Owner approval** — per AGENTS.md §7 protocol (plan → approval → execute),
   including the owner's decision on the mean-bias calibration question
   (§3 + `reports/pretraining_validation/A_reward_audit_advantage_decomposition.md`).

NEVER use `split=test` / `split=unseen_test` for experiments during training.
Unseen assets (ADA/DOT/LTC) stay out of training (sacred rule 11).

## 1. Required artifacts (verified inventory, 2026-12-28)

`python -m src.model.ckpt inspect models/latest.pt models/stable.pt models/best.pt`:

| checkpoint | update | arch | schema | names | state_dim | opt | xgb_id | loadable |
|---|---|---|---|---|---|---|---|---|
| models/latest.pt | **40000** | v3 | 2 | 94 | 99 | Y | 47a4934bf8… | OK |
| models/stable.pt | 39050 | v3 | 2 | 94 | 99 | Y | 47a4934bf8… | OK |
| models/best.pt | 39350 | v3 | 2 | 94 | 99 | Y | 47a4934bf8… | OK |

- All three are schema v2, migrated from the `*_pre_v2` archives (preserved),
  metric_version 3, arch_version v3.
- **None of them carries an `rng` key yet** (saved before the RNG-persistence
  change). `_restore_rng` tolerates this (returns False, logs a warning) —
  resuming them is safe; the FIRST save of the next session will start carrying
  RNG state.
- Dataset: `data/processed_v2` is schema v2 (94 market + 5 state = 99) and its
  `xgb_global.joblib` NOW carries `max_label_end_ts=2024-11-22 10:00`,
  `train_cutoff_ts`, `generation_id`, `target_definitions`,
  `training_config_fingerprint` (post-rebuild, 2026-12-28 — no longer legacy).
  LivePipeline constructs; strict loaders accept it.

## 2. Dataset rebuild — DONE and verified (2026-12-28)

The rebuild below was executed and accepted (historical record of the command):

```bash
.venv/bin/python -m src.dataset build \
    --raw-dir data/raw \
    --processed-dir data/processed_v2 \
    --unseen-symbols ADA/USDT DOT/USDT LTC/USDT \
    --config config/default.json
```

Acceptance checks — ALL HOLD on the current `data/processed_v2`:

- `feature_schema.json`: `schema_version=2`, 94 names, `state_dim=99`,
  `xgb.artifact_id = 114326d2e2d143dd0e7769e2d63aaed6a7536da8` (≠ legacy
  `47a4934bf8b2…`); artifact carries `max_label_end_ts = 2024-11-22 10:00`.
- Manifests carry the new columns (`xgb_artifact_id, xgb_cutoff_ts,
  valid_start_ts, valid_end_ts, excluded_rows, valid_rows,
  feature_schema_version, built_utc`); unseen manifests have
  `xgb_valid_idx > 0` (ADA 42867, LTC 42867, DOT 37336).
- Raw data ends 2026-12-27 22:00 UTC for all 20 assets (verified by tail).
- Determinism: the rebuild is byte-identical on re-run (proven 2026-12-27).
- Old build archived at `data/processed_v2_pre_rebuild/` (kept, not deleted).

## 3. Recommended starting checkpoint — **`models/latest.pt` (update 40000)**

Evidence:

- `latest.pt` = the continuous weight stream (rule 12: build on top of
  learning). `stable.pt@39050` is an OLDER weight snapshot (950 updates behind);
  resuming it discards the newest learning. `best.pt@39350` is a single-exam
  peak — the documented "lucky peak" trap (AGENTS.md §5: `best` is for
  comparison only, never the production/resume choice).
- Honest performance read (B's corrected statistics, asset-level clustering):
  stable.pt validation alpha **+0.20%**, asset-level t **+0.28**,
  CI95 **[−1.85%, +2.39%]** — the earlier t=2.91 was an overlap artifact.
  There is **no statistically significant edge yet**; more training is justified,
  and expectations must stay honest (AGENTS.md §1 realistic targets).
- Internal last-10 fair exams (from checkpoint eval_history):
  latest@40000 mean alpha +0.16%, stable@39050 +0.48%, both purity ≈ 0.
  Neither passes the gate criteria (alpha ≥ +0.5%, t > 2, purity > 0) — the
  reason the next wave is training, not deployment.
- Known issue carried into the session (owner decision pending — W3/B3):
  `reward_audit` on `latest.pt` reproduces a **dominance FAIL** (money variance
  share 77.1% = OK, but shaped mean-bias share 97.5% > 50%). The
  advantage-space decomposition (2026-12-28,
  `reports/pretraining_validation/A_reward_audit_advantage_decomposition.md`)
  shows this is **structural, not a metric artifact**: bleed (drawdown shaping)
  carries 29.7–30.4% of ADVANTAGE variance — more than money's 24.7% — with a
  near-orthogonal direction (corr +0.11), on BOTH latest and best. All shaped
  terms are aligned-or-orthogonal (corr ≥ 0), none perverse; cosine(adv_full,
  adv_money) ≈ 0.73–0.75. The reward is NOT modified (task rule); the three
  calibration levers are owner decisions (see report A).

## 4. Recommended configuration

Only ONE change, evidence-backed:

```json
"train_more_updates": 8000
```

- Rationale: `latest.pt` sits exactly at `cfg["updates"]=40000`. The new
  semantics (D): `train_more_updates` sets the target RELATIVE to the resume
  point → 40000 + 8000 = **48000**. Without it, `train()` raises the loud
  `RuntimeError: Nothing to train`. Using it avoids inflating the TOTAL
  `updates` key (which would change LR-schedule denominators on a legacy resume
  and reshape the whole remaining schedule).
- 8000 updates ≈ 31–33 h GPU at the measured ~14–15 s/update. Sessions run
  under `time_budget_hours=8` and checkpoint every 5 min, so a session ends
  cleanly (~1900–2000 updates) and the next resume recomputes the relative
  target (e.g. resume at 42000 → set `train_more_updates: 6000` to land on
  48000 exactly; or keep 8000 for an open-ended continuation).
- **Everything else unchanged** (no evidence justifies touching it):
  `num_envs=32, rollout_steps=512, minibatch_size=12, learning_rate=3e-4,
  entropy_coef=0.02, obs_noise=0.05, obs_dropout=0.1, weight_decay=1e-4,
  adapt_reset_on_resume=true, crisis_bias=0.15, eval_every=50,
  checkpoint_minutes=5, fee=0.001, slippage=0.0005, seed=42`.

## 5. EXACT training command (do NOT execute from this document)

```bash
# 1) config: add "train_more_updates": 8000  (see §4)
# 2) launch (survives the shell — do NOT use a plain background '&'):
./trainctl.sh resume 8
# 3) monitor:
./trainctl.sh status        # or: ./trainctl.sh log 20  /  ./trainctl.sh ui
# 4) stop safely (finishes the update, saves, exits):
./trainctl.sh stop
```

**The numeric argument = HOURS FOR THAT SESSION ONLY** (trainctl.sh maps it to
`--time-budget-hours`; it is NOT a target update count). Resolution of the
former `resume 8` vs `resume 31` contradiction: 8000 updates × ~14 s/update ≈
31 h of GPU — the FULL wave needs ~4 sessions of 8 h each (the hardware policy
in this section). `resume 8` starts session 1 of ~4; each later session
auto-resumes from `models/latest.pt` and recomputes the relative target (§4).
`resume 31` (one 31 h unattended session in the older audit report) contradicts
the 8 h session policy and is NOT recommended.

Hardware-aware notes (8GB VRAM / 16GB RAM — the proven envelope):

- Rollout buffers live pinned on CPU; the GPU only streams obs + activations.
  Do NOT raise `num_envs` or `rollout_steps` without measuring VRAM first.
- 8h budget/session, 5-min checkpoints, resumable at any update — no reason to
  run unattended sessions longer than the budget.

Expected FIRST output of session 1 (verified 2026-12-28 — all three lines are
correct behavior, not errors):

```
  [compat] XGB ARTIFACT MISMATCH: checkpoint trained on 47a4934bf8b2… but
           processed_dir now builds features with 114326d2e2d1… — weights are
           compatible (same schema), but xgb_dir_24/xgb_vol_24 inputs shift;
           expect a brief re-adaptation period. Measured (2026-12-28): corr
           0.88-0.94, mean|Δ| ~0.08 dir / ~0.05 vol prob units.
  [adapt] hyper-param state reset on resume (fresh LR/entropy)
  [updates] resume at 40000 + train_more_updates 8000 -> target 48000
```

## 6. Data state (refreshed 2026-12-28, verified)

- Raw refreshed: all 20 assets now end **2026-12-27 22:00 UTC** (+1391 candles
  each; was 2026-10-30 23:00 — staleness 58 days → ~2 h).
- Refresh was append-only, old rows bit-verified unchanged, no duplicates,
  chronological. Backup before refresh: `/tmp/opencode/raw_backup_20261228.tar.gz`.
- Residual historical gaps (pre-existing, Binance-side, left untouched):
  2020-cohort assets ~15 gaps totalling 47 h each; 2020-Q4 cohort ~10 gaps/30 h;
  single 2-h gaps for APT/ARB/ICP/OP; SUI gap-free. 1–2 zero-volume rows per
  asset (listing hour). No NaN/invalid OHLCV anywhere.

## 7. Monitoring requirements (during the session)

Watch the progress line (`update N/48000 portfolio=… val=… best=… stable=… ent=… kl=…`):

1. **`stable` is the only real metric** (mean of last 10 fair exams × purity).
   `best` is for comparison only. Success trend = stable climbing toward and
   past +0.5%; still ≈ 0/negative after thousands of updates with the new data
   → escalate the overfitting question to the owner (do not silently iterate).
2. **`ent` healthy −0.5…−4**. Below −8 for a stretch = penalty dose too high
   again (documented trap) → stop and report.
3. **`|kl| < 0.02`** almost every update (KL-guard band). Sustained 0.0 ent/kl
   or kl spikes → stop, inspect (`_adapt_on_eval` state, obs_dropout config).
4. **Fair eval every eval_every=50** is automatic (trainer.validate). Its
   per-eval alpha is segment-level (descriptive). Before any GATE decision, run
   the CLI in segments mode and read the ASSET-LEVEL line (t, CI95) — the
   honest test (B). Non-overlapping placement is the default
   (`fair_nonoverlap` absent in config → code default True; `segment_overlap: 0`).
5. **Reward-to-money honesty (C's diagnostics)** — run after any coefficient
   change and before gates:
   ```bash
   .venv/bin/python -m src.evaluation.reward_audit --checkpoint models/latest.pt --diagnostics
   ```
   Read: `corr(total reward, money)` (Pearson + Spearman — the optimizer must
   be paid for making money, not for shaped-term theater), per-component
   correlations, `suspicious` components (large std vs money, near-zero corr —
   the W-era pathology), episode totals. NOTE: the dominance gate currently
   FAILS on latest@40000 (mean-bias 97.3%) — treat as a known open issue for
   the owner, not a session blocker.
6. **No early stopping, ever** (sacred rule 6). `time_budget_hours` and the
   stop file are the only clean exit paths.

## 8. Known open items for the owner/orchestrator (blocking NONE of the above)

1. ~~Unseen-boundary enforcement gap in evaluation~~ — **FIXED** (verified
   2026-12-28): `fair_eval.py::sample_starts` and `sample_starts_nonoverlap`
   now clamp to `xgb_valid_idx` (`lo = max(start+margin, xgb_valid_idx+margin)`),
   as do all three `evaluate.py` entry points. The §10 leakage window is closed.
2. Dominance-gate FAIL on latest@40000 (§3) — **quantified and reframed** by the
   advantage-space decomposition (report A): structural bleed-dominance in
   advantage variance (29.7–30.4% > money 24.7%, corr +0.11), identical on
   latest and best. Owner decision required on the three calibration levers;
   the reward code was NOT touched.
3. ~~Legacy artifact blocks LivePipeline/paper~~ — **RESOLVED** by the §2
   rebuild: the artifact now carries `max_label_end_ts`; fail-closed no longer
   triggers; paper trading is technically unblocked (still gated by the
   training→validation→unseen→backtest→paper sequence, rule 14).
4. `xgb_vol_24` Variant B ablation (`migrate.py --reset-feature`) — **VERDICT:
   unnecessary for correctness** (report B): the old artifact's vol model was
   empirically already a forward-realized-vol classifier (AUC 0.709 vs
   fwd_vol>thr; 0.528 vs |fwd move|). Retained as an optional experiment only.

---
*Sacred rules untouched: Spot only, no riba, one shared model, model decides
with learned trust, dollar-portfolio objective, no early stop, unseen assets
reserved for generalization, val/test/unseen untouched during training.*
