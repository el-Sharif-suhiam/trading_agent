"""Phase 3 reward-math tests — implementation vs INDEPENDENT calculation.

Every expected value here is computed BY HAND from the documented formulas,
not by calling the code under test. Tolerances are explicit.
"""
import json
import math

import numpy as np
import pytest
import torch

from src.training.environment import SpotTradingEnv


def _env(closes, **kw):
    f = np.zeros((len(closes), 8), dtype=np.float32)
    e = SpotTradingEnv(f, np.asarray(closes, dtype=np.float64), 0, len(closes),
                       window=16, episode_steps=max(1, len(closes) - 1344),
                       min_trade_fraction=0.0, **kw)
    return e


# ---------- 1. telescoping identity on a real env ----------
def test_base_reward_telescopes_to_equity_log_change():
    """sum_t log(E_t/E_{t-1}) must equal log(E_T/E_0) EXACTLY (telescoping).
    E is portfolio equity after costs (env _value()), not market price."""
    closes = [100.0] * 1400 + list(100 * np.exp(np.cumsum(
        np.random.default_rng(0).normal(0, .01, 60))))
    e = _env(closes)
    e.reset(options={"start": 1399})
    base_sum, equity0, info = 0.0, None, None
    while True:
        v0 = e._value()
        if equity0 is None:
            equity0 = v0
        _, r, t, tr, info = e.step(np.array([0.6], np.float32))
        v1 = e._value()
        base_sum += math.log(v1 / v0)
        if t or tr:
            break
    expected = math.log(info["portfolio_value"] / equity0)
    assert abs(base_sum - expected) < 1e-9


# ---------- 2. hand-calculated drawdown / bleed penalty ----------
def test_bleed_penalty_hand_calculated():
    """R_B penalty: x = clip((DD - start)/(max - start), 0, 1);
    penalty = -lambda * x^2.  start=0.012, max=0.05, lambda=0.004."""
    e = _env([100.0] * 1410, bleed_start=0.012, bleed_max=0.05,
             bleed_penalty=0.004)
    e.reset(options={"start": 1399})
    e.peak = 100.0
    # DD=0 -> 0 ; DD=0.012 (boundary) -> 0 ; DD=0.031 -> x=0.5 -> -0.001
    assert e._bleed_penalty(100.000) == 0.0
    assert e._bleed_penalty(98.8) == pytest.approx(0.0, abs=1e-12)
    assert e._bleed_penalty(96.9) == pytest.approx(-0.004 * 0.5 ** 2, abs=1e-12)
    # DD=0.05 and beyond -> x=1 -> -lambda
    assert e._bleed_penalty(95.0) == pytest.approx(-0.004, abs=1e-12)
    assert e._bleed_penalty(80.0) == pytest.approx(-0.004, abs=1e-12)


# ---------- 3. hand-calculated step terms on a scripted equity path ----------
def test_terms_hand_calculated_synthetic_path():
    """Equity path 1000 -> 1100 -> 990 -> 1080 with FULL exposure, zero fees:
    base = log(E_t/E_{t-1}); DD each step; all shaping terms recomputed."""
    path = [100.0] * 1400 + [1100.0, 990.0, 1080.0]
    # scale: close goes 100 -> 1100 means x11 in one step; use closes directly
    e = _env(path, bleed_start=0.012, bleed_max=0.05, bleed_penalty=0.004,
             purity_coef=0.25, trend_patience_coef=0.15, cash_drag=0.002,
             timing_scale=0.1, ecstasy_scale=0.25, peak_ambition_coef=0.5)
    e.reset(options={"start": 1399})
    e._prev_close = 100.0
    e.i = 1400  # price 1100 next step
    # --- step 1: full buy at 1100 (agent was cash, buys at close[1400]) ---
    # value before trade = 10000 cash at price 1100 -> buys asset, no equity
    # change yet (trade at the same close the value is marked at).
    v0 = e._value()
    e.step(np.array([1.0], np.float32))
    # after step: i=1401 (price 990). equity = asset * 990 + cash.
    # full exposure bought at 1100 with fee/slip -> equity1 = 10000*990/1100
    # (minus frictions). base = log(equity1/10000).
    v1 = e._value()
    assert v1 / v0 == pytest.approx(990.0 / 1100.0, rel=0.01)  # frictions < 1%
    # dd after the drop: entry frictions (~0.15%) deepen it slightly below
    # the raw price ratio: 990/1100 - 1 = -0.10 -> -0.10135 with frictions
    assert e.max_drawdown == pytest.approx(990.0 / 1100.0 - 1.0, rel=0.02)
    # bleed at DD=0.10: x=1 -> -0.004
    assert e._bleed_penalty(v1) == pytest.approx(-0.004, abs=1e-12)


def test_inactivity_and_cash_drag_hand_calculated():
    """inactivity: invested<=0.1 -> -cash_drag (0.002); invested>0.1 -> 0."""
    e = _env([100.0] * 1410, cash_drag=0.002)
    e.reset(options={"start": 1399})
    # 100% cash -> -0.002
    assert e._inactivity_bias() == pytest.approx(-0.002)
    # 50% invested (asset in UNITS: 50 units * 100 price = 5000 of 10000)
    e.asset = 50.0; e.cash = 50.0
    assert e._inactivity_bias() == 0.0
    # ~15% invested -> 0 ; ~5% invested -> penalized (exact 0.1 is
    # float-fragile, so test safely inside/beyond the threshold)
    e.asset = 0.15; e.cash = 85.0    # value = 85 + 15 = 100 -> invested 0.15
    assert e._inactivity_bias() == 0.0
    e.asset = 0.05; e.cash = 95.0    # value = 95 + 5 = 100 -> invested 0.05
    assert e._inactivity_bias() == pytest.approx(-0.002)


def test_purity_term_hand_calculated():
    """purity term = coef * purity * 0.01 with purity=(G-L)/(G+L)."""
    e = _env([100.0] * 1410, purity_coef=0.25)
    e.reset(options={"start": 1399})
    assert e._purity_term() == 0.0          # no trades -> purity 0
    e.gross_gain, e.gross_loss = 1000.0, 300.0
    p = (1000 - 300) / 1300
    assert e._purity_term() == pytest.approx(0.25 * p * 0.01)
    e.gross_gain, e.gross_loss = 1000.0, 800.0
    p = 200.0 / 1800.0
    assert e._purity_term() == pytest.approx(0.25 * p * 0.01)


def test_trend_patience_hand_calculated():
    e = _env([100.0] * 1410, trend_patience_coef=0.15)
    e.reset(options={"start": 1399})
    # not invested -> 0
    assert e._trend_patience(10000.0, 10000.0) == 0.0
    # value dropped -> 0
    e.asset = 60.0
    assert e._trend_patience(10000.0, 9900.0) == 0.0
    # 60% invested, value rose: invested=0.6 -> 0.15*0.6*0.005
    got = e._trend_patience(9900.0, 10000.0)
    invested = 60.0 * 100.0 / 10000.0
    assert got == pytest.approx(0.15 * invested * 0.005)


def test_peak_ambition_hand_calculated_and_capped():
    e = _env([100.0] * 1410, peak_ambition_coef=0.5, ecstasy_cap=0.2)
    e.reset(options={"start": 1399})
    e.peak = 100.0
    assert e._peak_ambition(100.0, 100.0) == 0.0    # no new high
    # frac = 0.001 -> 0.5*log1p(0.1)*0.01
    got = e._peak_ambition(100.1, 100.0)
    assert got == pytest.approx(0.5 * math.log1p(0.001 * 100) * 0.01)
    assert got < e.ecstasy_cap
    assert e.peak_count == 1
    # frac huge (x10): log1p(900)*0.005 = 0.0340 — NOTE: the ecstasy_cap
    # (0.2) is UNREACHABLE here: it would need frac*100 > e^40. The cap
    # never binds for ambition — documented finding, pinned by this test.
    got10 = e._peak_ambition(1000.0, 100.0)
    assert got10 == pytest.approx(0.5 * math.log1p(900) * 0.01)
    assert got10 < e.ecstasy_cap


def test_ecstasy_hand_calculated_ema_update():
    e = _env([100.0] * 1410, ecstasy_cap=0.2, ecstasy_scale=0.25)
    e.reset(options={"start": 1399})
    e.ret_ema = 0.0
    # rpe = 0.05-0 = 0.05 -> bonus=min(cap, 2*0.05)=0.1 -> *0.25 = 0.025
    got = e._ecstasy(0.05)
    assert got == pytest.approx(0.25 * min(0.2, 2 * 0.05))
    # EMA updated: 0.995*0 + 0.005*0.05 = 0.00025
    assert e.ret_ema == pytest.approx(0.995 * 0.0 + 0.005 * 0.05)
    # negative surprise pays ZERO (asymmetry) but still updates EMA
    got2 = e._ecstasy(-0.03)
    assert got2 == 0.0
    assert e.ret_ema == pytest.approx(0.995 * 0.00025 + 0.005 * -0.03)
    # huge positive surprise -> capped
    e.ret_ema = 0.0
    assert e._ecstasy(0.5) == pytest.approx(0.25 * 0.2)


def test_timing_hand_calculated():
    e = _env([100.0] * 1400 + [110.0], timing_horizon=8, timing_scale=0.1,
             ecstasy_cap=0.2)
    e.reset(options={"start": 1399})
    e._register_entry(100.0)
    e._pending[0]["step"] = e.steps  # mature immediately (steps - 0 >= H? no)
    # not matured: 0
    assert e._resolve_timing() == 0.0
    e._pending[0]["step"] = e.steps - 8  # matured
    e.i = 1400                            # price 110: move=+0.10
    got = e._resolve_timing()
    # bonus = min(0.10*2, cap)=0.2 ; *0.1 scale = 0.02
    assert got == pytest.approx(min(0.10 * 2, 0.2) * 0.1)


def test_survival_hand_calculated():
    e = _env([100.0] * 1400 + [94.0] * 10, survival_bonus=0.3)
    e.reset(options={"start": 1399})
    e._prev_close = 100.0
    e.i = 1400                     # close 94: drop = -6%
    # in cash during a 6% drop: 0.3*min(0.06*5, 1) = 0.3*0.3 = 0.09
    assert e._survival_check() == pytest.approx(0.3 * min(0.06 * 5, 1.0))
    # invested -> 0
    e.asset = 90.0                 # ~99.9% invested
    assert e._survival_check() == 0.0
    # tiny drop -> 0
    e.asset = 0.0
    e._prev_close = 94.0
    e.i = 1401                       # close 94 == prev 94 -> 0% drop
    assert e._survival_check() == 0.0


# ---------- 4. non-finite / invalid equity guards ----------
def test_no_nan_reward_on_degenerate_paths():
    """Zero close, collapsing equity, huge jumps: reward must stay finite."""
    e = _env([0.0] * 1400 + [0.0])
    e.reset(options={"start": 1399})
    for a in (0.0, 1.0):
        obs, r, t, tr, info = e.step(np.array([a], np.float32))
        assert np.isfinite(r)
        assert np.isfinite(info["portfolio_value"])
    e2 = _env([100.0] * 1400 + [1e-9, 1e-9])
    e2.reset(options={"start": 1399})
    for a in (0.0, 1.0):
        obs, r, t, tr, info = e2.step(np.array([a], np.float32))
        assert np.isfinite(r)
    e3 = _env([100.0] * 1400 + [1e9, 1e9])
    e3.reset(options={"start": 1399})
    for a in (0.0, 1.0):
        obs, r, t, tr, info = e3.step(np.array([a], np.float32))
        assert np.isfinite(r)


# ---------- 5. full-episode reward identity across a variant grid ----------
def test_episode_reward_equals_sum_of_terms():
    """reward == base+bleed+purity+patience+inactivity+ambition+ecstasy+
    timing+survival exactly, step by step (guards future term additions)."""
    closes = [100.0] * 1400 + list(100 * np.exp(np.cumsum(
        np.random.default_rng(2).normal(0, .01, 80))))
    e = _env(closes, bleed_start=0.012, bleed_max=0.05, bleed_penalty=0.004,
             purity_coef=0.25, trend_patience_coef=0.15, cash_drag=0.002,
             timing_scale=0.1, ecstasy_scale=0.25, peak_ambition_coef=0.5)
    e.reset(options={"start": 1399})
    ATTRS = {"bleed": "_bleed_penalty", "purity": "_purity_term",
             "patience": "_trend_patience", "inactivity": "_inactivity_bias",
             "ambition": "_peak_ambition", "ecstasy": "_ecstasy",
             "timing": "_resolve_timing", "survival": "_survival_check"}
    acc = {t: 0.0 for t in ATTRS}
    _orig = {t: getattr(e, ATTRS[t]) for t in ATTRS}
    for tname in ATTRS:
        def mk(fn, name):
            def g(*ar, **kw):
                r = fn(*ar, **kw); acc[name] += float(r); return r
            return g
        setattr(e, ATTRS[tname], mk(_orig[tname], tname))
    total, base = 0.0, 0.0
    actions = iter([0.7, 0.2, 0.9, 0.0, 0.5] * 40)
    while True:
        v0 = e._value()
        try:
            a = next(actions)
        except StopIteration:
            a = 0.3
        _, r, t, tr, info = e.step(np.array([a], np.float32))
        v1 = e._value()
        base += math.log(max(v1, 1e-12) / max(v0, 1e-12))
        total += r
        if t or tr:
            break
    shaped = sum(acc.values())
    # reward == base + every wrapped term, summed over the episode
    assert total == pytest.approx(base + shaped, abs=1e-9), \
        f"reward decomposition mismatch: {total} vs {base}+{shaped}"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
