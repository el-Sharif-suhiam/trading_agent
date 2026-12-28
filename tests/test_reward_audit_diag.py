"""Agent-C additive reward-audit diagnostics tests.

Covers the NEW diagnostics block in src/evaluation/reward_audit.py
(pearson/spearman helpers, suspicious-component report, episode totals)
WITHOUT changing any existing gate. Expected values are computed
independently (manual formulas / a replicated episode loop), never by
calling the code under test twice and comparing.
"""
import math

import numpy as np
import pytest
import torch

from src.evaluation.reward_audit import (audit, pearson, spearman,
                                         suspicious_components,
                                         episode_totals)
from src.training.environment import SpotTradingEnv


# ---------- helpers ----------------------------------------------------------

class FakeDist:
    def __init__(self, a, b):
        self.concentration1 = a
        self.concentration0 = b


class FakeModel:
    """Deterministic stand-in policy: always concentrates on `act`."""

    def __init__(self, act=0.5):
        self.act = act

    def __call__(self, obs, hs=None):
        n = obs.shape[0]
        a = torch.full((n, 1), float(self.act) * 2.0)
        return FakeDist(a, torch.full((n, 1), 2.0)), None, None


class FakeDS:
    """Mimics the slice of AssetDataset that audit() consumes."""

    def __init__(self, features, close, start, end):
        self.a = {"symbol": "TEST/USDT", "features": features,
                  "close": close, "start": start, "end": end,
                  "xgb_valid_idx": 0}

    def sample(self, rng, steps, window, crisis_bias=0.0):
        m = max(window, 1344)
        lo = self.a["start"] + m
        hi = self.a["end"] - steps - 1
        assert hi > lo
        return self.a, int(rng.integers(lo, hi + 1))


def make_cfg(**over):
    cfg = {"rollout_steps": 64, "window": 16, "fee": 0.001,
           "slippage": 0.0005, "initial_cash": 10000.0,
           "crisis_bias": 0.0, "bleed_start": 0.012, "bleed_max": 0.05,
           "bleed_penalty": 0.004, "purity_coef": 0.25,
           "trend_patience_coef": 0.15, "ecstasy_cap": 0.2,
           "timing_horizon": 8, "survival_bonus": 0.3,
           "peak_ambition_coef": 0.5, "obs_noise": 0.0,
           "obs_dropout": 0.0, "cash_drag": 0.002,
           "timing_scale": 0.1, "ecstasy_scale": 0.25}
    cfg.update(over)
    return cfg


def make_ds(steps, seed=7, drift=0.0):
    """Synthetic asset long enough for the 1344-row weekly frame margin."""
    n_pre = 1399
    n = n_pre + 1344 + steps + 10
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.01, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    feats = np.zeros((n, 8), dtype=np.float32)
    return FakeDS(feats, close, n_pre, n - 1)


def replicate_episode(ds, cfg, act, seed=1000):
    """Independent episode loop replicating audit()'s collection: returns
    per-step money series, total series and episode accounting record."""
    rng = np.random.default_rng(seed)
    asset, s = ds.sample(rng, cfg["rollout_steps"], cfg["window"],
                         crisis_bias=cfg.get("crisis_bias", 0.15))
    e = SpotTradingEnv(asset["features"], asset["close"], asset["start"],
                       asset["end"], cfg["window"], cfg["rollout_steps"],
                       cfg["fee"], cfg["slippage"], cfg["initial_cash"],
                       bleed_start=cfg.get("bleed_start", .012),
                       bleed_max=cfg.get("bleed_max", .05),
                       bleed_penalty=cfg.get("bleed_penalty", .004),
                       purity_coef=cfg.get("purity_coef", .25),
                       trend_patience_coef=cfg.get("trend_patience_coef", .15),
                       ecstasy_cap=cfg.get("ecstasy_cap", .2),
                       timing_horizon=cfg.get("timing_horizon", 8),
                       survival_bonus=cfg.get("survival_bonus", .3),
                       peak_ambition_coef=cfg.get("peak_ambition_coef", .5),
                       obs_noise=cfg.get("obs_noise", 0.0),
                       obs_dropout=cfg.get("obs_dropout", 0.0),
                       cash_drag=cfg.get("cash_drag", 0.0),
                       timing_scale=cfg.get("timing_scale", 1.0),
                       ecstasy_scale=cfg.get("ecstasy_scale", 1.0))
    e.reset(seed=1, options={"start": s})
    money, total = [], []
    exposure_sum = 0.0
    reward_sum = 0.0
    while True:
        v0 = e._value()
        _, r, t, tr, info = e.step(np.array([act], np.float32))
        v1 = e._value()
        money.append(math.log(max(v1, 1e-12) / max(v0, 1e-12)))
        total.append(float(r))
        exposure_sum += e.asset * e.close[e.i] / max(v1, 1e-12)
        reward_sum += float(r)
        if t or tr:
            break
    return (np.array(money), np.array(total),
            {"reward_sum": reward_sum, "v0": e.initial_cash,
             "v1": info["portfolio_value"], "fees": e.fees,
             "slippage": e.slippage_paid, "trades": e.trades,
             "exposure_sum": exposure_sum, "steps": e.steps,
             "gross_gain": e.gross_gain, "gross_loss": e.gross_loss,
             "max_drawdown": e.max_drawdown,
             "turnover": e.fees / cfg["fee"] / e.initial_cash})


# ---------- 1. correlation helpers vs manual computation ---------------------

def test_pearson_and_spearman_match_manual_computation():
    x = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2, -0.3, 0.4, 0.05])
    y = np.array([1.0, 2.0, 1.5, 2.5, 0.5, 1.8, 1.2, 2.9, 0.7, 2.1])
    # manual Pearson from the defining formula
    xm, ym = x - x.mean(), y - y.mean()
    expected_p = float((xm * ym).mean() / (x.std() * y.std()))
    assert pearson(x, y) == pytest.approx(expected_p, abs=1e-12)
    # manual Spearman from rank-difference formula (no ties here)
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    d = rx - ry
    expected_s = 1.0 - 6.0 * float((d ** 2).sum()) / (len(x) * (len(x) ** 2 - 1))
    assert spearman(x, y) == pytest.approx(expected_s, abs=1e-9)
    # perfect monotone series -> spearman exactly +-1
    assert spearman(np.arange(10.0), np.arange(10.0) ** 3) == pytest.approx(1.0)
    assert spearman(np.arange(10.0), -np.arange(10.0)) == pytest.approx(-1.0)


def test_pearson_zero_variance_returns_nan_not_crash():
    assert math.isnan(pearson(np.ones(10), np.arange(10.0)))
    assert math.isnan(spearman(np.ones(10), np.arange(10.0)))
    assert math.isnan(pearson(np.array([]), np.array([])))


# ---------- 2. audit diagnostics vs the replicated episode -------------------

def test_audit_correlation_matches_manual_episode_computation():
    # Note: FakeModel(0.6) produces mean action = 0.6*2 / (0.6*2 + 2) = 0.375
    # (Beta(1.2, 2.0) mean), not 0.6. Use the correct value in the comparison.
    steps = 64
    cfg = make_cfg(rollout_steps=steps)
    ds = make_ds(steps, drift=0.0)
    st = audit(FakeModel(0.6), cfg, ds, torch.device("cpu"),
               n_envs=1, steps=steps)
    # replicate with the model's actual mean action (0.375), not the
    # FakeModel's init argument (0.6)
    expected_action = 0.6 * 2.0 / (0.6 * 2.0 + 2.0)   # = 0.375
    money, total, ep = replicate_episode(ds, cfg,
                                         np.float32(expected_action))
    d = st["_diagnostics"]
    assert d["reward_money_pearson"] == pytest.approx(
        float(np.corrcoef(total, money)[0, 1]), abs=1e-9)
    # episode totals must match the independent loop exactly
    got = d["episode_totals"]
    assert got["n_episodes"] == 1
    assert got["total_reward"] == pytest.approx(ep["reward_sum"], rel=1e-9)
    assert got["fees_total"] == pytest.approx(ep["fees"], rel=1e-9)
    assert got["slippage_total"] == pytest.approx(ep["slippage"], rel=1e-9)
    assert got["trades_total"] == ep["trades"]
    assert got["realized_pnl"] == pytest.approx(
        ep["gross_gain"] - ep["gross_loss"], rel=1e-9)
    assert got["net_return_mean"] == pytest.approx(ep["v1"] / ep["v0"] - 1.0,
                                                   rel=1e-9)
    assert got["max_drawdown_worst"] == pytest.approx(ep["max_drawdown"],
                                                      rel=1e-9)
    # exposure: audit sums info['position']; the independent path recomputes
    # asset*close/value from env internals - must agree
    assert got["exposure_mean"] == pytest.approx(
        ep["exposure_sum"] / ep["steps"], rel=1e-9)
    # turnover cross-check: fees/fee/equity from two code paths
    assert got["turnover_mean"] == pytest.approx(ep["turnover"], rel=1e-9)


# ---------- 3. zero-variance component does not crash ------------------------

def test_audit_zero_variance_components_do_not_crash():
    steps = 32
    cfg = make_cfg(rollout_steps=steps, purity_coef=0.0,
                   trend_patience_coef=0.0, ecstasy_scale=0.0,
                   timing_scale=0.0, peak_ambition_coef=0.0,
                   bleed_penalty=0.0, cash_drag=0.0, survival_bonus=0.0)
    # constant closes -> every component AND money have zero variance
    n_pre = 1399
    n = n_pre + 1344 + steps + 10
    ds = FakeDS(np.zeros((n, 8), dtype=np.float32),
                np.full(n, 100.0), n_pre, n - 1)
    st = audit(FakeModel(0.5), cfg, ds, torch.device("cpu"),
               n_envs=2, steps=steps)
    # with all shaping = 0, total reward == money per step exactly, so the
    # correlation is exactly 1 (the entry fee gives the series its variance;
    # a TRULY constant series would yield NaN — covered by the helper test
    # test_pearson_zero_variance_returns_nan_not_crash)
    assert st["_diagnostics"]["reward_money_pearson"] == pytest.approx(1.0)
    assert st["_diagnostics"]["reward_money_spearman"] == pytest.approx(1.0)
    # NaN-correlation components are never flagged as suspicious
    assert st["_diagnostics"]["suspicious"] == []
    # gate still computed (all-zero comparison) without exceptions
    assert "dominance_ok" in st["_summary"]


# ---------- 4. suspicious-component flag -------------------------------------

def test_suspicious_flag_fires_on_large_std_zero_corr_only():
    comp = {"loud": {"std": 0.02}, "tied": {"std": 0.02},
            "quiet": {"std": 0.001}}
    corr = {"loud": 0.01, "tied": 0.80, "quiet": 0.0}
    flags = suspicious_components(comp, corr, money_std=0.01)
    names = [f["name"] for f in flags]
    assert names == ["loud"]          # large std + near-zero corr fires
    # zero-variance / NaN-correlation components are never flagged
    flags2 = suspicious_components({"flat": {"std": 0.0}},
                                   {"flat": float("nan")}, money_std=0.01)
    assert flags2 == []
    # edge: exactly at thresholds -> ratio fires, corr boundary stays silent
    flags3 = suspicious_components({"edge": {"std": 0.005}},
                                   {"edge": 0.15}, money_std=0.01)
    assert flags3 == []


def test_suspicious_flag_via_audit_on_noisy_env():
    """A component with large std and near-zero money corr arises when a
    shaping term fires regardless of PnL: cash_drag a huge value fires every
    cash step, and the timing bonus fires on entries without tracking PnL.
    At least one component must be flagged (the measured W-era pathology)."""
    steps = 48
    cfg = make_cfg(rollout_steps=steps)
    cfg["cash_drag"] = 0.5
    ds = make_ds(steps, drift=0.0005, seed=11)
    model = FakeModel(0.05)          # mostly in cash -> drag fires most steps
    st = audit(model, cfg, ds, torch.device("cpu"), n_envs=1, steps=steps)
    flags = {f["name"] for f in st["_diagnostics"]["suspicious"]}
    # the near-zero-corr large-std pathology must be caught (whichever
    # component exhibits it on this seed)
    assert len(flags) >= 1, (
        f"no suspicious component flagged; component corrs: "
        f"{st['_diagnostics']['component_money_pearson']}, "
        f"base std {st['base']['std']}")
    # sanity: every flagged component has the pathology's signature
    for f in st["_diagnostics"]["suspicious"]:
        assert f["std_ratio"] >= 0.5 and f["abs_corr"] < 0.15


# ---------- 5. gates unchanged on a healthy synthetic case -------------------

def test_existing_gates_unchanged_by_diagnostics_on_healthy_case():
    steps = 64
    cfg = make_cfg(rollout_steps=steps, purity_coef=0.02,
                   ecstasy_scale=0.05, timing_scale=0.02,
                   peak_ambition_coef=0.1, bleed_penalty=0.004)
    ds = make_ds(steps, drift=0.001, seed=3)
    st = audit(FakeModel(0.8), cfg, ds, torch.device("cpu"),
               n_envs=2, steps=steps)
    # replicate the ORIGINAL gate formula from the component table exactly
    comp = {k: v for k, v in st.items()
            if isinstance(v, dict) and k not in ("_summary", "_diagnostics")}
    money = comp["base"]
    total_std = math.sqrt(sum(v["std"] ** 2 for k, v in comp.items()
                              if k != "base"))
    shaped_mean = sum(abs(v["mean"]) for k, v in comp.items() if k != "base")
    drip_share = shaped_mean / (shaped_mean + abs(money["mean"]) + 1e-30)
    expected_ok = (all(money["std"] >= 2.0 * v["std"] for k, v in comp.items()
                       if k != "base") and drip_share <= 0.5)
    assert st["_summary"]["dominance_ok"] == expected_ok
    # the diagnostics block itself carries no gate keys
    assert "dominance_ok" not in st["_diagnostics"]
    # healthy up-drift: total reward should be strongly money-correlated
    assert st["_diagnostics"]["reward_money_pearson"] > 0.8


def test_episode_totals_identity_realized_plus_unrealized():
    """v1 - v0 == realized + unrealized (dollars) per the diagnostics'
    own definition - an internal-consistency check."""
    steps = 48
    cfg = make_cfg(rollout_steps=steps)
    ds = make_ds(steps, drift=0.0008, seed=5)
    eps = []
    for k in range(2):
        eps.append(replicate_episode(ds, cfg, np.float32(0.4 + 0.2 * k),
                                     seed=1000 + k)[2])
    tot = episode_totals(eps)
    v0 = sum(e["v0"] for e in eps)
    v1 = sum(e["v1"] for e in eps)
    assert tot["unrealized_pnl"] == pytest.approx(
        (v1 - v0) - tot["realized_pnl"], rel=1e-9)
    assert tot["n_episodes"] == 2
    assert tot["trades_total"] == sum(e["trades"] for e in eps)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
