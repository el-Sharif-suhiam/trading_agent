# Agent C — Checkpoint/resume semantics verification
Date: 2026-12-28 | CPU-only; real checkpoints loaded read-only; smoke writes to /tmp only

## 1. Field restore — VERIFIED (existing + inspected)
tests/test_trainer_resume_integrity.py::test_resume_restores_everything proves,
on a tiny synthetic trainer: model weights bit-equal, optimizer exp_avg/exp_avg_sq
bit-equal, update/best_val/stable_val, eval_history, weight_decay = CFG value
(not saved), LR + adapt scales, global RNG (torch/numpy/python). Code-read
confirms _load_checkpoint restores: update_i, best_val, stable_val, adapt,
eval_records, rng, + (new, Agent B) artifact-mismatch notice.

## 2. RNG state — verified caveat
All three real checkpoints (latest 40000 / best 39350 / stable 39050) have NO
`rng` key → resume works with the documented warning path (test: test_legacy_
checkpoint_without_rng_key_resumes). The smoke test proves the FIRST resumed
session establishes and saves RNG (`rng: True` in the /tmp smoke checkpoint).
→ No bit-reproducibility claim for the first resumed session; from the second
session on, the RNG stream is continuous.

## 3. Update-target arithmetic — VERIFIED live on the real checkpoint
Dry-run resume of the real models/latest.pt (CPU, dataset = data/processed_v2):
- loads cleanly at update 40000 (weights + optimizer + adapt + eval_history);
- with current config (updates=40000, no train_more_updates): loud
  RuntimeError "Nothing to train: effective target 40000 <= current update
  40000" — precondition #2 of NEXT_TRAINING_READINESS is real and necessary;
- with train_more_updates=8000: prints "resume at 40000 + train_more_updates
  8000 -> target 48000" and TRAINS — smoke ran update 40001 (75s CPU, kl=8e-05,
  ent=-0.21 — healthy) then stopped cleanly on the 0.02h budget. New save
  carries rng=True and xgb_artifact_id=114326d2… (current artifact stamped).
- invalid values: train_more_updates=0 → falls to TOTAL semantics → same loud
  error; NEGATIVE (new test) → target = update_i + negative → same loud
  RuntimeError "Nothing to train". No silent rewind path exists.

## 4. latest.pt vs best/stable — resume choice CONFIRMED correct
trainctl.sh hardcodes --resume models/latest.pt. latest.pt (40000) is the most
advanced state incl. optimizer/adapt — the only correct continuation point
(doctrine: no wasted learning). best.pt (39350) and stable.pt (39050) would
REWIND 650–950 updates and carry stale adapt states (lr_scale 0.125 / ent 4.0
from the memorization era vs latest's 0.25/2.0). They remain evaluation/
production snapshots only. Note: best/stable adapt states would ALSO be reset
by adapt_reset_on_resume=true if anyone resumed from them — but latest remains
the right choice.

## 5. Real-checkpoint resume verification transcript (condensed)
  [compat] XGB ARTIFACT MISMATCH: 47a4934bf8b2… vs 114326d2e2d1… (warning only)
  [adapt] hyper-param state reset on resume (fresh LR/entropy)
  resumed from models/latest.pt at update 40000 (best 2.29%, stable 0.24%)
  [updates] resume at 40000 + train_more_updates 8000 -> target 48000
  update 40001/48000 portfolio=9068 ent=-0.20812 kl=8e-05 75.0s
  time budget reached; stopping — SMOKE OK
Suite: 178 passed (added test_negative_train_more_updates_raises_loudly).
