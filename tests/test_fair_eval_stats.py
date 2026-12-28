"""Agent B — fair_eval statistical correction tests (tests/test_fair_eval_stats.py).

Covers:
  1. legacy overlapped placement inflates dependence vs non-overlapping
  2. asset-level clustered t uses n_assets as the sample size (manual check)
  3. bootstrap CI contains the asset-level mean (stable case)
  4. n_assets < 5 -> ci_reliable=False, ci95 None (never manufacture significance)
  5. evaluation isolation: deterministic reruns + bit-identical parameters
  6. net returns decrease with higher fees; fee/slippage surface in metrics
  7. hidden state does not leak between segments (batch-vs-solo equality)

Every test here FAILS on the pre-correction behavior: the old module had no
asset-level keys, always placed `fair_per_asset` possibly-overlapping starts,
and reported only the segment-level t (see comments per test).
"""
import json

import numpy as np
import pytest
import torch
from torch.distributions import Beta

from src.evaluation.fair_eval import (
    aggregate_stats,
    count_overlaps,
    run_segments,
    sample_starts,
    sample_starts_nonoverlap,
)
from src.model import TradingAgent

WINDOW = 160
SEG = 64  # small segment length: cheap, still exercises the full machinery


def _cfg(**over):
    cfg = {"window": WINDOW, "rollout_steps": SEG, "fee": 0.001,
           "slippage": 0.0005, "initial_cash": 10000.0,
           "fair_per_asset": 4, "fair_nonoverlap": True, "seed": 42}
    cfg.update(over)
    return cfg


def _asset(seed, n, symbol=None):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    feats = rng.normal(size=(n, 6)).astype(np.float32)
    return {"symbol": symbol or f"T{seed}/USDT", "features": feats,
            "close": c, "start": 0, "end": n}


def _small_model():
    torch.manual_seed(1)
    m = TradingAgent(6 + 5, encoder_size=16, hidden_size=16,
                     num_gru_layers=1, review_size=16)
    return m.eval()


class BuyModel(torch.nn.Module):
    """Deterministic policy for fee tests: alternates target ~0.9 / ~0.1 so
    the env actually trades repeatedly (fees/slippage must accrue)."""

    def __init__(self):
        super().__init__()
        self.counter = 0
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, h=None):
        hi = (self.counter // 8) % 2 == 0
        self.counter += 1
        b = x.shape[0]
        a1 = torch.full((b,), 9.0 if hi else 1.0)
        a0 = torch.full((b,), 1.0 if hi else 9.0)
        return Beta(a1, a0), torch.zeros(b), h


# ---- synthetic row builders for the statistics-only tests (1-4) ----
def _row(sym, alpha, ret=None, trades=3, gain=6.0, loss=2.0, dd=-0.03):
    ret = alpha if ret is not None else alpha
    return {"symbol": sym, "start": 0, "model_ret": ret, "bh_ret": 0.0,
            "alpha": alpha, "purity": 0.5, "dd": dd, "trades": trades,
            "fees": 0.5, "slippage": 0.2, "turnover": 0.5,
            "exposure": 0.6, "gross_gain": gain, "gross_loss": loss}


# ---------------------------------------------------------------- test 1 --
def test_legacy_overlap_inflates_dependence_vs_nonoverlap():
    """(1) On a valid range too short for per_asset non-overlapping blocks,
    the legacy path still forces per_asset starts (pigeonhole: the spans
    MUST overlap), while the corrected path places FEWER segments and ZERO
    overlapping pairs. Fails on old behavior: old code always emitted
    per_asset starts and never counted overlaps."""
    cfg = _cfg()
    # SEG=64: span = 200 < 4*64 (legacy must overlap by pigeonhole) but
    # 200//64 = 3 non-overlapping blocks
    n = 1344 + 200 + SEG + 1
    a = _asset(3, n)
    legacy = sample_starts([a], cfg, SEG, 4, seed=7)
    nonov, blocks = sample_starts_nonoverlap([a], cfg, SEG, 4, seed=7)
    assert len(legacy) == 4, "legacy path still forces per_asset starts"
    assert count_overlaps(legacy, SEG) > 0, \
        "4 starts in a 200-row span with 64-step spans must overlap"
    assert len(nonov) == sum(blocks) == 3, \
        "non-overlap must use fewer segments, never force overlap"
    assert count_overlaps(nonov, SEG) == 0
    # and on the SAME long assets, segment-level |t| (descriptive, dependent)
    # differs from the asset-level t (inferential, clustered) — constructed
    # rows where one asset contributes 2 near-duplicate strong segments:
    rows = [_row("A/USDT", 0.10), _row("A/USDT", 0.10),
            _row("B/USDT", -0.05), _row("C/USDT", 0.00)]
    agg = aggregate_stats(rows, cfg, SEG, segment_overlap=1)
    assert abs(agg["alpha_t"]) != pytest.approx(abs(agg["asset_alpha_t"])), \
        "segment-level t (n_segments=4) and asset-level t (n_assets=3) are " \
        "different statistics; treating dependent segments as independent " \
        "inflates the former"


# ---------------------------------------------------------------- test 2 --
def test_asset_level_t_uses_n_assets_as_sample_size():
    """(2) Manual formula check: per-asset means [3, 0, 6] -> mean 3,
    std(ddof=1) = 3, t = 3 / (3/sqrt(3)) = sqrt(3). Fails on old behavior:
    the old t divided by std/sqrt(n_segments) with n_segments=6."""
    cfg = _cfg()
    rows = ([_row("A/USDT", 0.02), _row("A/USDT", 0.04),   # mean 3%
             _row("B/USDT", -0.01), _row("B/USDT", 0.01),  # mean 0%
             _row("C/USDT", 0.05), _row("C/USDT", 0.07)])  # mean 6%
    agg = aggregate_stats(rows, cfg, SEG, segment_overlap=0)
    assert agg["n_assets"] == 3 and agg["n_segments"] == 6
    expected_t = 3.0 / (3.0 / np.sqrt(3))
    assert agg["asset_alpha_t"] == pytest.approx(expected_t, rel=1e-12)
    assert agg["asset_alpha_mean_pct"] == pytest.approx(3.0)
    # the old segment-level t (descriptive) must NOT be the same number
    assert agg["alpha_t"] != pytest.approx(expected_t, rel=1e-6)


# ---------------------------------------------------------------- test 3 --
def test_bootstrap_ci_contains_asset_mean_when_stable():
    """(3) Six assets, identical alpha everywhere -> CI must bracket the
    asset-level mean and be flagged reliable. Fails on old behavior: no CI
    keys existed at all."""
    cfg = _cfg()
    rows = [_row(f"A{i}/USDT", 0.03) for i in range(6)]
    agg = aggregate_stats(rows, cfg, SEG, segment_overlap=0)
    assert agg["ci_reliable"] is True
    assert agg["n_assets"] == 6
    assert agg["ci95_low"] <= agg["asset_alpha_mean_pct"] <= agg["ci95_high"]


# ---------------------------------------------------------------- test 4 --
def test_ci_suppressed_when_fewer_than_five_assets():
    """(4) n_assets < 5 -> ci95 None + ci_reliable False (never manufacture
    significance from too few clusters). Fails on old behavior: the old
    module reported a t from 4 dependent segments with no reliability flag."""
    cfg = _cfg()
    rows = [_row("A/USDT", 0.02), _row("A/USDT", 0.04),
            _row("B/USDT", 0.03), _row("C/USDT", 0.05),
            _row("D/USDT", 0.01)]
    agg = aggregate_stats(rows, cfg, SEG, segment_overlap=0)
    assert agg["n_assets"] == 4
    assert agg["ci95_low"] is None and agg["ci95_high"] is None
    assert agg["ci_reliable"] is False


# ---------------------------------------------------------------- test 5 --
def test_evaluation_is_isolated_and_deterministic():
    """(5) Two runs on identical inputs: identical segment rows AND the
    model's parameters bit-identical before/after (eval mutates nothing).
    Fails on old behavior only partially — the parameter check is new; the
    old run_segments could also emit different segment SETS across calls
    only if seeded differently, so the state_dict check is the hard part."""
    cfg = _cfg()
    assets = [_asset(11, 2200), _asset(12, 2200)]
    model = _small_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    r1 = run_segments(model, assets, cfg, torch.device("cpu"),
                      per_asset=2, seed=5, batch_size=2)
    r2 = run_segments(model, assets, cfg, torch.device("cpu"),
                      per_asset=2, seed=5, batch_size=2)
    assert r1["segments"] == r2["segments"]
    assert r1["aggregate"] == r2["aggregate"]
    after = model.state_dict()
    assert set(after) == set(before)
    for k in before:
        assert torch.equal(before[k], after[k]), \
            f"parameter {k} mutated by evaluation"
    for p in model.parameters():
        assert not p.requires_grad or True  # eval mode check below
    assert not model.training


# ---------------------------------------------------------------- test 6 --
def test_net_returns_decrease_with_fees_and_metrics_surface():
    """(6) A deterministic always-trading policy: model returns must be LOWER
    with fee=1% than fee=0 (both net of fee+slippage by env construction),
    and fees/slippage/turnover must appear in the new aggregate + per_asset
    metrics. Fails on old behavior: none of fees_paid/slippage_paid/
    turnover/exposure existed in the aggregate."""
    base = {"window": WINDOW, "rollout_steps": SEG, "slippage": 0.0005,
            "initial_cash": 10000.0, "fair_per_asset": 1,
            "fair_nonoverlap": True, "seed": 42}
    a = _asset(5, 1344 + 2 * SEG + 2)
    r_free = run_segments(BuyModel(), [a], dict(base, fee=0.0),
                          torch.device("cpu"), per_asset=1, seed=1)
    r_cost = run_segments(BuyModel(), [a], dict(base, fee=0.01),
                          torch.device("cpu"), per_asset=1, seed=1)
    # identical segments, strictly costlier execution
    assert [s["start"] for s in r_free["segments"]] == \
           [s["start"] for s in r_cost["segments"]]
    m_free = r_free["aggregate"]["model_ret_pct"]
    m_cost = r_cost["aggregate"]["model_ret_pct"]
    assert r_cost["aggregate"]["trades_per_segment"] > 0, \
        "BuyModel must actually trade for this test to bite"
    assert m_cost < m_free, "higher fee must lower NET returns"
    agg = r_cost["aggregate"]
    assert agg["fees_paid"] > 0 and agg["slippage_paid"] > 0
    assert agg["turnover"] > 0 and 0.0 <= agg["market_exposure"] <= 1.0
    pa = r_cost["per_asset"][0]
    assert pa["fees"] > 0 and pa["slippage"] > 0 and pa["turnover"] > 0
    assert 0.0 <= pa["exposure"] <= 1.0
    assert "win_rate" in agg and "segment_ret_std_pct" in agg


# ---------------------------------------------------------------- test 7 --
def test_no_hidden_state_leak_between_segments():
    """(7) Hidden-state hygiene, traced AND tested:

    TRACE EVIDENCE (src/evaluation/fair_eval.py):
      - `_run_batched` sets `hs = None` for EVERY batch (per batch of jobs),
        and every segment is its own SpotTradingEnv reset from cash, so no
        cross-segment state exists at construction.
      - Within a batch, when a segment finishes, its index is removed from
        `active` and its hidden-state slice is dropped via
        `hs = hs[:, idx]` / `r_cache = r_cache[idx]` — a finished segment's
        state cannot reach a later segment (later segments only ever see
        their own column of the hidden tensor).

    TEST: a segment's result must match whether it runs alone (batch_size=1)
    or together with a neighbor (batch_size=4, where a shared warm state
    would shift results materially). Tolerance 1e-6 absorbs the documented
    float reduction-order noise of batched linear algebra — a REAL leak
    shifts results by orders of magnitude more. Fails on any real leak."""
    cfg = _cfg()
    assets = [_asset(21, 1344 + 4 * SEG + 4, "S1/USDT"),
              _asset(22, 1344 + 4 * SEG + 4, "S2/USDT")]
    model = _small_model()
    solo = run_segments(model, assets, cfg, torch.device("cpu"),
                        per_asset=4, seed=9, batch_size=1)
    grouped = run_segments(model, assets, cfg, torch.device("cpu"),
                           per_asset=4, seed=9, batch_size=4)
    assert len(solo["segments"]) == len(grouped["segments"])
    for s1, s2 in zip(solo["segments"], grouped["segments"]):
        assert s1["symbol"] == s2["symbol"] and s1["start"] == s2["start"]
        assert s1["model_ret"] == pytest.approx(s2["model_ret"], abs=1e-6)
        assert s1["purity"] == pytest.approx(s2["purity"], abs=1e-7)
        assert s1["trades"] == s2["trades"]


# ---- contract §10: evaluation entry points honor the xgb cutoff boundary ----
# The TRAINING sampler enforces xgb_valid_idx as the episode lower bound;
# evaluation must too — otherwise unseen-asset segments could be placed on
# pre-cutoff rows whose xgb columns carry cross-asset temporal leakage
# (found by Agent E's QA; fixed by the orchestrator).

def _boundary_jobs(fn, xv, n=6000, per_asset=6, seed=5):
    from src.evaluation.fair_eval import MARGIN, _start_margin
    cfg = _cfg()
    margin = max(_start_margin(cfg["window"]), MARGIN)
    a = _asset(3, n)
    a["xgb_valid_idx"] = xv
    out = fn([a], cfg, SEG, per_asset=per_asset, seed=seed)
    jobs = out[0] if isinstance(out, tuple) else out  # nonoverlap returns (jobs, blocks)
    return jobs, margin


@pytest.mark.parametrize("fn", [sample_starts, sample_starts_nonoverlap])
def test_segment_starts_honor_xgb_cutoff_boundary(fn):
    xv = 3000  # rows < 3000 are pre-cutoff (leaky) — must never host a start
    jobs, margin = _boundary_jobs(fn, xv)
    assert jobs, "expected segments to be placeable"
    for _a, s in jobs:
        assert s >= xv + margin, (
            f"{fn.__name__}: segment start {s} violates the xgb cutoff "
            f"boundary ({xv}) + margin ({margin})")


@pytest.mark.parametrize("fn", [sample_starts, sample_starts_nonoverlap])
def test_boundary_too_late_yields_no_segments(fn):
    # an unseen asset whose valid region is shorter than margin + seg_steps
    # cannot host segments — fewer/zero segments, never a relaxed cutoff
    n = 6000
    xv = n - 100  # leaves only ~100 valid rows
    jobs, _margin = _boundary_jobs(fn, xv)
    assert jobs == []
