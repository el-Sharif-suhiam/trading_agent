# NEXT_TRAINING_READINESS.md — Operational guide for the next training session

> Written 2026-12-28 by the QA/readiness agent (Agent E). Report-only deliverable;
> nothing in this guide has been executed except the verifications noted.
> Binding references: `docs/CONTRACT_v2.md`, `AGENTS.md` (section 0 sacred rules).

## 0. TL;DR — the four pre-conditions

1. **Rebuild the processed dataset** — the artifact in `data/processed_v2` is
   LEGACY (no `max_label_end_ts`); the new fail-loud code rejects it.
   Exact command in §2.
2. **Set `train_more_updates` in config** — `latest.pt` is already at
   update 40000 = `cfg["updates"]`; a plain resume now raises the new loud
   `RuntimeError` instead of silently no-oping. Set `"train_more_updates": 8000`.
3. **Tests green** — 169 passed + `compileall` clean as of this writing.
4. **Owner approval** — per AGENTS.md §7 protocol (plan → approval → execute).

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
- Dataset: `data/processed_v2` is schema v2 (94 market + 5 state = 99) BUT its
  `xgb_global.joblib` lacks `max_label_end_ts` → **it is a LEGACY artifact**
  under the new temporal-validity contract (§10). Consequences, verified live:
  - `LivePipeline(processed_dir="data/processed_v2")` raises `FeatureSchemaError`
    at construction (fail-closed — paper trading stays blocked until rebuild). ✅ intended
  - `load_global_artifact(...)` default-strict rejects it for unseen use. ✅ intended
  - A rebuild is REQUIRED before training/paper regardless (new manifest
    columns + cutoff-bearing artifact + refreshed raw data, §2).

## 2. Required dataset version — rebuild (exact command)

Rebuild on the **refreshed raw data** (raw now ends 2026-12-27 22:00 UTC for all
20 assets — see §6 below):

```bash
.venv/bin/python -m src.dataset build \
    --raw-dir data/raw \
    --processed-dir data/processed_v2 \
    --unseen-symbols ADA/USDT DOT/USDT LTC/USDT \
    --config config/default.json
```

Acceptance checks after the build (all must hold):

- `feature_schema.json`: `schema_version=2`, 94 names, `state_dim=99`,
  `xgb.artifact_id` non-empty and DIFFERENT from `47a4934bf8b29275e4da7c23687b65b8d9babf2e`
  (the legacy id) — the artifact now carries `max_label_end_ts`.
- Every manifest row has the new columns filled:
  `xgb_artifact_id, xgb_cutoff_ts, valid_start_ts, valid_end_ts, excluded_rows,
  valid_rows, feature_schema_version, built_utc`.
- Unseen manifests: `xgb_valid_idx` > 0 (first row strictly after
  `xgb_cutoff_ts`), `excluded_rows == xgb_valid_idx`.
- `models/latest.pt` `xgb_artifact_id` (47a4934bf8…) will NO LONGER match the
  new artifact id — **expected**. The xgb columns' target semantics are
  unchanged; the artifact is refit on the same eligible train rows plus
  refreshed history. Continue on top of learning (rule 12); do NOT migrate
  (dimensions are identical); do NOT restart from scratch.
- Re-run the suite: `.venv/bin/python -m pytest tests/ -q` — all green.

Note: a rebuild rewrites `data/processed_v2/` in place. `data/raw` backup:
`/tmp/opencode/raw_backup_20261228.tar.gz` (pre-refresh state, 20 files, verified).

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
- Known issue to carry into the session: `reward_audit` on `latest.pt`
  reproduces a **dominance FAIL** (money variance share 76.3% = OK, but shaped
  mean-bias share 97.3% > 50% — ecstasy+timing+bleed means dominate the money
  mean). Verified identical under pre-change code, i.e. it is a property of the
  current checkpoint/calibration, NOT of Agent C's additive diagnostics.
  It must be revisited before any gate (W3 rule: re-audit after any
  coefficient change).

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

Hardware-aware notes (8GB VRAM / 16GB RAM — the proven envelope):

- Rollout buffers live pinned on CPU; the GPU only streams obs + activations.
  Do NOT raise `num_envs` or `rollout_steps` without measuring VRAM first.
- 8h budget/session, 5-min checkpoints, resumable at any update — no reason to
  run unattended sessions longer than the budget.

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

1. **Unseen-boundary enforcement gap in evaluation** (found in QA, needs an
   owner decision + small fix): `derive_unseen_valid_idx` is correctly
   timestamp-based and the training sampler enforces it
   (`dataset.py::sample`: `lo = max(start+M, xgb_valid_idx+M)`), and manifests
   record `excluded_rows` — but the evaluation entry points do NOT clamp:
   `fair_eval.py::sample_starts`/`sample_starts_nonoverlap` use
   `lo = a["start"] + margin` and `evaluate.py::run/run_batch/run_regime`
   likewise. After the rebuild, an unseen segments eval could still place
   segments over pre-cutoff rows (whose xgb columns were scored by the
   artifact trained up to the cutoff — exactly the §10 leakage). Suggested
   fix (one line each): honor `a.get("xgb_valid_idx", 0)` as the lower bound
   alongside `a["start"]` in those three functions. Not implemented here
   (report-only).
2. Dominance-gate FAIL on latest@40000 (§3) — revisit doctrine calibration
   (W3) with the owner before the next gate round.
3. Legacy artifact in `data/processed_v2` blocks LivePipeline/paper until the
   §2 rebuild — intended fail-closed; rebuild resolves it, no code change.

---
*Sacred rules untouched: Spot only, no riba, one shared model, model decides
with learned trust, dollar-portfolio objective, no early stop, unseen assets
reserved for generalization, val/test/unseen untouched during training.*
