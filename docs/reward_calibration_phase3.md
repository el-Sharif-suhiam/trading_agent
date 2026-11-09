# Phase 3 — Reward Correction & Coefficient Calibration Report

Date: 2026-11-09 · Checkpoint analyzed: `models/stable.pt` (update 37700)
All experiments: small CPU model (CUDA unavailable this machine — driver state;
needs reboot), identical data (`data/processed`, 95 features), paired validation
battery (fixed seed 1234, 2 segments/asset × 17 assets), 2 training seeds per arm,
150 PPO updates each. These compare reward STRUCTURES at equal budget; production
confirmation at full scale is required before switching (below).

## 1. Original reward (variant C, `src/training/environment.py::step` L369-379)

```
R(t) = base + bleed + purity + patience + inactivity + ambition + ecstasy
         + timing + survival
```

| Term | Formula (exact) | Coefficient | Range/step | Measured mean/ep* | r(growth) | r(turn) | Unintended incentive |
|---|---|---|---|---|---|---|---|
| base | log(E_t/E_{t−1}) | 1.0 | unbounded | +0.096 | 1.00 | +0.70 | — (this IS net growth) |
| bleed | −λ·x², x=clip((DD−start)/(max−start),0,1) | λ=0.004 | [−0.004,0] | −0.592 | +0.49 | +0.09 | none |
| purity | 0.25·(G−L)/(G+L)·0.01 — paid EVERY step on running purity | 0.25·0.01 | [−0.0025,0.0025] | +0.407 | +0.76 | +0.64 | drip locks in early luck; not event feedback |
| patience | 0.15·invested·0.005 if value rose | 0.15·0.005 | [0,0.00075] | +0.051 | +0.14 | +0.53 | small |
| inactivity | −cash_drag if invested ≤ 0.1 | 0.002 | {0,−0.002} | 0.0 (never fires) | — | — | push to ≥10% exposure |
| ambition | 0.5·log1p(frac·100)·0.01 on new highs | 0.5·0.01 | [0, cap**] | +0.048 | +0.96 | +0.78 | cap UNREACHABLE (needs frac>e⁴⁰) |
| ecstasy | 0.25·min(2·max(RPE,0), cap) | 0.25 | [0,0.05] | +0.460 | +0.44 | +0.82 | asymmetric: pays in losing episodes (+0.39) |
| timing | 0.1·min(move·2, cap) matured entries | 0.1 | [0,0.02] | +0.297 | +0.74 | +0.92 | ~pure turnover farming |
| survival | 0.3·min(\|drop\|·5,1) if in cash & drop>2% | 0.3 | [0,0.3] | 0.0 (never fires) | — | — | cash-farming in volatile regimes |

\* 16 real episodes, current policy, train split (`logs/reward_analysis_c.json`).
\** cap=ecstasy_cap=0.2; ambition cap never binds (pinned by test).

**Money = 12.5% of episode reward; shaped mean-bias share = 93.5% (reward_audit now FAILs).**
The W3 gate passed because it compares per-step STDs — deterministic drips have ~0
std. ecstasy+timing paid **+0.56 combined per episode even when the model lost money**.

## 2. New reward (selected: variant B3)

```
DD_t   = 1 − E_t / max(E_0..E_t)                    # current drawdown
x_t    = clip((DD_t − 0.012) / (0.05 − 0.012), 0, 1) # EXCESS drawdown
R_B(t) = log(E_t / E_{t−1}) − λ_dd · x_t²           # λ_dd = 0.008
```

Penalty definition: **excess current drawdown** (not change, not raw DD) —
quadratic ramp from a 1.2% free-breathing zone, saturating at DD ≥ 5%.

| Coefficient | Old | New | Evidence |
|---|---|---|---|
| bleed_penalty (λ_dd) | 0.004 | **0.008** | monotone curve, peak at 0.008 (see §5) |
| cash_drag | 0.002 | **0.0** | B4 hurt: net −3.04% vs B −1.26% |
| purity_coef | 0.25 | **0.0** | drip form is mean-bias; purity GOAL still better under B (+0.33 vs +0.07) |
| trend_patience_coef | 0.15 | **0.0** | tiny, r(growth)=0.14 |
| ecstasy_scale / ecstasy_cap | 0.25 / 0.2 | **0.0** | asymmetric drip, paid in losing episodes |
| timing_scale | 0.1 | **0.0** | r(turnover)=0.92 — churn farming |
| survival_bonus | 0.3 | **0.0** | never fired under current policy; farmable |
| peak_ambition_coef | 0.5 | **0.0** | harmless but noise; r(growth)=0.96 is mechanical |

## 3. Experiments (equal budget, paired validation segments, 2 seeds)

| Arm | net% ±sd | alpha% (t) | beatBH | MaxDD% | purity | turn/d |
|---|---|---|---|---|---|---|
| A pure | −3.87 ±0.42 | +2.60 (+1.56) | 75% | −14.6 | +0.03 | 1.7 |
| B2 λ=0.002 | −1.72 ±0.38 | +4.75 (+2.05) | 75% | −9.5 | −0.15 | 1.8 |
| B λ=0.004 | −1.26 ±0.25 | +5.21 (+1.75) | 74% | −7.1 | +0.31 | 1.6 |
| **B3 λ=0.008** | **−0.43 ±0.09** | **+6.04 (+1.89)** | 75% | **−4.6** | **+0.33** | 1.2 |
| B5 λ=0.012 | −0.48 ±0.46 | +5.99 (+1.88) | — | −4.8 | +0.24 | 1.5 |
| B6 λ=0.016 | −0.46 ±0.56 | +6.01 (+2.02) | — | −6.8 | +0.40 | 2.3 |
| B4 B+cash_drag | −3.04 ±0.35 | +3.42 (+1.71) | 74% | −12.5 | +0.07 | 1.4 |
| C original | −4.60 ±0.40 | +1.87 (+1.33) | 76% | −16.6 | +0.07 | 1.3 |

Selection metrics used: net return, maxDD, Sharpe/Sortino (per-segment), Calmar,
turnover, purity, seed-variance — **never training reward**.

## 4. Loophole tests (all pinned in `tests/test_reward_exploit.py`, green)

- Never-trade dominated on rising market (cash_drag) — BUT cash_drag itself hurt
  training; removed. Coward-domination now comes only from money terms.
- Pure variant: reward ≡ log(E_T/E_0) exactly (telescoping, tol 1e-12/1e-15).
- Timing pays only on improving entries (falling tape → 0).
- Survival requires cash-before-drop; invested never earns it.
- No terminal/truncation free reward (per-step caps hold; max |step| < 0.5).
- Ambition cap unreachable — documented, pinned.
- Churn probes on synthetic paths: purity+bleed punish churn (no trivial farm).

## 5. Verification & rationale

- **Telescoping identity**: sum_t log(E_t/E_{t−1}) = log(E_T/E_0), verified
  2.15e-15 on real episodes, pinned at 1e-9 in tests (`tests/test_reward_math.py`).
- λ curve monotone-rising then flat: 0.002→−1.72, 0.004→−1.26, 0.008→−0.43,
  0.012→−0.48, 0.016→−0.46. Peak 0.008 = best net, lowest seed-sd (0.09),
  lowest DD. λ=0.016 raises turnover 2.3/d and variance → rejected.
- Why a DD penalty at all (vs pure A): A halves neither DD; B3 halves C's DD
  (−4.6% vs −16.6%) while improving net by +4.2pp. The penalty is the only
  shaping that survives evidence — it is variance reduction on the money signal
  itself, not a parallel objective.
- Purity irony: the doctrine's purity GOAL (G≫L) is better served without the
  purity shaping (B3 +0.33 vs C +0.07) — the drip form bought the opposite.

## 6. Deployment (requires owner approval — config/default.json untouched)

```json
"bleed_penalty": 0.008, "cash_drag": 0.0, "purity_coef": 0.0,
"trend_patience_coef": 0.0, "ecstasy_cap": 0.0, "survival_bonus": 0.0,
"peak_ambition_coef": 0.0, "timing_scale": 0.0, "ecstasy_scale": 0.0
```
Then: resume training from `models/latest.pt` (rule 12 — no retrain from
scratch), re-run `reward_audit` (must now PASS), re-run gates 1-3.

Caveats (honest): small model + 150 updates compares structures, not final
performance; 2 seeds per arm (directions consistent, magnitudes indicative);
test split untouched throughout; CUDA broken on this machine — full-scale
confirmation needs the GPU (reboot to clear driver state).

Commits: reward tooling + tests (phase3), reward_audit mean-bias gate (50eff55).
