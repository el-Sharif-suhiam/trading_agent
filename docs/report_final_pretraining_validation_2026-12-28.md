# Final Pre-Training Validation Report — 2026-12-28

> Orchestrator: sequential engineering audits (A→B→C→D→E, one agent at a time
> per owner instruction) over baseline `56515be`. CPU-only diagnostics; no new
> training session launched; no checkpoint touched; reward code untouched.
> Detailed evidence: `reports/pretraining_validation/A|B|C_*.md`.

## VERDICT: READY — conditional on two owner approvals

The system is technically ready to launch the next wave (40000 → 48000):
dataset rebuilt and verified, resume semantics proven live on the real
checkpoint, artifact swap quantified and now loudly guarded, 178 tests green.
Nothing blocks the launch except the owner's go-ahead — and one calibration
decision that should precede the 31 h GPU commitment (below).

## What was verified (all on the REAL artifacts, CPU)

1. **Resume semantics (Agent C)** — dry-run resume of `models/latest.pt`:
   loads at update 40000 (weights/optimizer/adapt/eval_history). Current
   config → loud `RuntimeError: Nothing to train` (necessary, by design).
   With `train_more_updates: 8000` → target 48000; smoke ran update 40001
   (75 s CPU, kl 8e-05, ent −0.21 — healthy), clean budget stop, save carries
   RNG + current artifact id. Negative/zero/missing `train_more_updates`
   values all hit the loud guard (no silent rewind). latest.pt is the correct
   resume point (best/stable would rewind 650–950 updates with stale adapt).
   All three real checkpoints lack `rng` → first resumed session establishes
   it; bit-reproducibility holds only from the second session on.
2. **XGB artifact swap (Agent B)** — old `47a4934bf8…` vs new `114326d2e2…`
   on identical inputs: corr 0.876–0.888 (dir) / 0.935–0.980 (vol); mean|Δ|
   ≈ 0.079 dir / 0.05 vol (prob units); sign agreement 81–95%; statistically
   equivalent models (dir AUC 0.5489 vs 0.5482; vol AUC 0.7092 vs 0.7104).
   Scaler essentially unchanged (worst feature 1.3% relative). **Decisive**:
   the old artifact's vol model was ALREADY a forward-realized-vol classifier
   (AUC 0.709 vs fwd_vol>thr vs 0.528 vs |fwd move|) → the "stale-meaning
   weights" fear is refuted; Variant A (keep migrated weights) is correct;
   Variant B ablation unnecessary. New trainer behavior: loud
   `[compat] XGB ARTIFACT MISMATCH` warning on resume (was silent).
3. **Reward mean-bias FAIL root cause (Agent A)** — new advantage-space
   decomposition tool (`src/evaluation/advantage_decomposition.py`). Finding:
   GAE is AFFINE in rewards (A(r1)+A(r2) = A(r1+r2)+A(0)); after A(0)-centering,
   the FAIL has a real correlate: **bleed carries 29.7–30.4% of advantage
   variance — more than money (24.7–24.8%) — with near-orthogonal direction
   (corr +0.11)**, identical on latest and best → STRUCTURAL (reward design ×
   GAE persistence: autocorrelated drawdown penalties accumulate ~1/(1−γλ)≈16
   steps). All shaped terms are aligned-or-orthogonal (corr ≥ 0), none
   perverse; cosine(adv_full, adv_money) ≈ 0.73–0.75. Historical echo of the
   22× variance bug, attenuated to 1.14× but still the #1 gradient signal.
   **Reward NOT modified** — the fix is a calibration decision (W3/B3).
4. **Docs (Agent D)** — `resume N` semantics resolved: N = session HOURS
   (`--time-budget-hours`), NOT update target; 8000 updates ≈ 31 h GPU ≈ four
   8 h sessions; `resume 8` is correct, `resume 31` (older report) contradicts
   the 8 h session policy. Raw-data freshness contradiction resolved: all 20
   raw CSVs verified ending 2026-12-27 22:00 UTC. Prior open item (unseen
   boundary in evaluation) verified FIXED; legacy-artifact blocker RESOLVED by
   the rebuild. `NEXT_TRAINING_READINESS.md` updated to the post-rebuild state
   (authoritative); CONTRACT_v2 §5 extended with the artifact-continuity rule.

## Owner decisions requested (before or with the launch)

1. **Launch approval** (§7 protocol): add `"train_more_updates": 8000` to
   `config/default.json`, then `./trainctl.sh resume 8` (first of ~4 sessions).
2. **Mean-bias calibration** (W3/B3) — evidence now quantified; choose one:
   a. Keep as-is: accept bleed-dominance as doctrine #9 working (losses stay
      small) and judge by stable/OOS metrics — zero code change;
   b. Attenuate bleed further / restructure to per-trade (reduces its
      advantage variance; needs reward_audit re-run + short re-validation);
   c. Leave reward, accept that the 31 h wave may reproduce the same
      no-alpha outcome (honest expectation).
   Not deciding (a) vs (b) does not block training, but (b) BEFORE the wave
   would make the 31 h measure the new calibration instead of the old one.

## Deliverables (exactly one commit, no push)

- New: `src/evaluation/advantage_decomposition.py`,
  `tests/test_advantage_decomposition.py` (3 tests),
  `reports/pretraining_validation/{A,B,C}_*.md`, this report.
- Modified: `src/trainer.py` (+18: artifact-continuity warning),
  `tests/test_trainer_resume_integrity.py` (+59: mismatch + negative-target
  tests), `docs/NEXT_TRAINING_READINESS.md` (authoritative update),
  `docs/CONTRACT_v2.md` (§5 resume-time artifact continuity).
- Untouched, verified: `models/*.pt` (latest mtime unchanged), reward
  (`environment.py`), architecture (`agent.py`), dataset binaries, raw data.
- Tests: **178 passed** (173 → 178); compileall clean.

## Sacred-rule compliance

Spot-only scope unchanged; no riba-adjacent anything; one shared model
untouched; model decides (no new forced rules); dollar-portfolio objective
untouched; no early-stop added; unseen assets out of training (xgb boundary
verified enforced in training AND evaluation); val/test/unseen untouched
during all diagnostics (CPU rollouts used train split only).
