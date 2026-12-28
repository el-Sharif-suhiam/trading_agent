# Agent A — Reward mean-bias FAIL: root cause via advantage decomposition
Date: 2026-12-28 | Checkpoints: latest.pt(40000), best.pt(39350) | Dataset: data/processed_v2 (rebuilt) | CPU-only

## Verdict (classification: A — confirmed real, structural; B3 decision = owner's)
The reward_audit mean-bias gate FAIL (97.5% shaped share) is NOT a metric artifact.
It has a direct ADVANTAGE-space correlate — the space PPO actually optimizes
(after per-batch advantage normalization, which removes any constant offset, so
what matters is variance shares and directions):

| term       | adv_var_share (latest) | (best) | corr(adv_k, money) latest | std_ratio |
|------------|-----------------------|--------|---------------------------|-----------|
| base/money | 24.7%                 | 24.8%  | 1.000                     | 1.000     |
| bleed      | **29.7%**             | **30.4%** | +0.11 (near-orthogonal) | **1.14**  |
| purity     | 21.8%                 | 23.3%  | +0.22                     | 0.92      |
| ecstasy    | 12.5%                 | 11.5%  | +0.33                     | 0.66      |
| timing     | 12.5%                 | 10.5%  | +0.53                     | 0.66      |
| ambition   | 1.1%                  | 1.2%   | +0.60                     | 0.18      |
| patience   | 0.2%                  | 0.1%   | +0.09                     | 0.05      |
| inactivity/survival | 0%           | 0%     | — (never fire; exposure 53.5%) | 0   |

- cosine(adv_full, adv_money) = 0.73 (latest) / 0.75 (best) → shaped terms rotate
  the optimization objective meaningfully away from pure money.
- **Identical on both checkpoints → STRUCTURAL (reward design × GAE persistence),
  not a property of latest@40000.**
- Mechanism: bleed fires persistently during drawdowns (autocorrelated), so GAE
  accumulates ~1/(1−γλ)≈16 steps of correlated penalty → its advantage variance
  beats money's despite raw-reward std 4.5× smaller. Same class as the historical
  22× variance bug, now attenuated to 1.14× but still the #1 gradient signal.
- Not perverse: all corr(adv_k, money) ≥ 0 — drips are aligned or orthogonal,
  none anti-correlated. Orthogonal bleed pressure = "exit early / stay flat".

## Mathematical finding (new, guarded by tests)
GAE is AFFINE, not linear, in rewards: A(r1)+A(r2) = A(r1+r2) + A(0), where
A(0) = gae(zero rewards) is the value-baseline/bootstrap constant. Per-component
attribution MUST center each component's advantage by A(0). ppo.py's per-batch
advantage normalization already removes this constant in real training, so the
variance shares above are faithful to what PPO optimizes.

## Deliverables (additive only — reward NOT modified)
- src/evaluation/advantage_decomposition.py — CPU diagnostic:
  `python -m src.evaluation.advantage_decomposition --checkpoint models/latest.pt`
- tests/test_advantage_decomposition.py — 3 tests (hand-checked recursion,
  affine-identity trap, centered-attribution invariant).
- Full suite: 176 passed (was 173).

## Implication for the owner's B3 decision (no change made)
If the owner wants money to dominate LEARNING (not just the reward mean), the
levers are: (a) further reduce bleed_penalty, (b) reduce its persistence
(bleed_start higher / per-trade instead of per-step), (c) accept it as doctrine
#9 working as designed and judge by stable/OOS metrics instead. All three are
owner decisions; evidence is now quantified for whichever is chosen.
