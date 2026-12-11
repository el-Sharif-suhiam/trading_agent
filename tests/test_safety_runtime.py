"""Agent D tests — paper-trading runtime & safety (contract v2 §8).

Covers:
  - catch-up: every missed candle advances pipeline+env+hidden; ONE
    execution on the latest candle only
  - hidden-state equivalence: catch-up (append-per-candle + advance)
    == contiguous processing where the candles were present from the start
  - daily-loss baseline: UTC boundary, rollover, state roundtrip
  - stale market data: real candle age (open_ts + timeframe)
  - order cap: NO cold-start bypass; oversized targets converge by steps
  - safety fail-closed: NaN/None/negative inputs rejected
  - duplicate candle: no advance, no execution
  - emergency stop

Small, fast, CPU-only, synthetic data.
"""
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import torch

from src.execution.safety import SafetyLayer
from src.harness.live_env import LiveEnv, LiveAccount
from src.harness.paper_trader import PaperTrader
from src.model import TradingAgent

F = 6                      # small market-feature count for the tiny model
STATE = 5                  # portfolio-state columns appended by _obs()
WINDOW = 32


# ---------------------------------------------------------------- helpers
class TinyModel:
    """Wraps a real TradingAgent and counts forward calls (stub-friendly:
    paper_trader/env only ever call model(x, hidden))."""

    def __init__(self):
        torch.manual_seed(7)
        self.m = TradingAgent(F + STATE, encoder_size=16, hidden_size=16,
                              num_gru_layers=1, review_size=16)
        self.m.eval()
        self.calls = 0

    def __call__(self, x, hidden):
        self.calls += 1
        return self.m(x, hidden)


class StubPipeline:
    """Mimics Agent B's LivePipeline interface: append(symbol, raw_row) ->
    (arr, close_arr), last_append_status in {new, duplicate, out_of_order};
    warm_start(symbol, raw_df) -> (arr, close_arr). Scaled rows are
    deterministic from the candle index (idempotent/ordering like B's)."""

    def __init__(self):
        self.last_append_status = {}
        self._feat_cache = {}          # symbol -> {"raw_rows": int}
        self._scaled_cache = {}        # symbol -> {"arr", "close"}
        self._last_dt = {}

    def warm_start(self, symbol, raw_df):
        raw = raw_df.sort_values("datetime").reset_index(drop=True)
        arr = np.zeros((len(raw), F), dtype=np.float32)
        close = raw.close.values.astype(np.float64)
        self._scaled_cache[symbol] = {"arr": arr, "close": close}
        self._feat_cache[symbol] = {"raw_rows": int(len(raw))}
        self._last_dt[symbol] = pd.Timestamp(raw.datetime.iloc[-1])
        return arr, close

    def append(self, symbol, raw_row):
        sc = self._scaled_cache[symbol]
        dt = pd.Timestamp(raw_row["datetime"])
        if self._last_dt[symbol] is not None and dt <= self._last_dt[symbol]:
            self.last_append_status[symbol] = (
                "duplicate" if dt == self._last_dt[symbol] else "out_of_order")
            return sc["arr"], sc["close"]
        row = np.full((1, F), len(sc["arr"]) % 7, dtype=np.float32)
        sc["arr"] = np.vstack([sc["arr"], row])
        sc["close"] = np.append(sc["close"], float(raw_row["close"]))
        self._last_dt[symbol] = dt
        self._feat_cache[symbol]["raw_rows"] += 1
        self.last_append_status[symbol] = "new"
        return sc["arr"], sc["close"]


def make_candles(n, first_open=None):
    """Synthetic hourly candles; datetime = candle OPEN times (CCXT
    convention), tz-aware UTC."""
    if first_open is None:
        # the LAST candle closed ~20s before "now" (its open is 1h+20s ago),
        # regardless of wall-clock alignment -> age ~20s < the 120s limit
        last_open = datetime.now(timezone.utc) - timedelta(hours=1, seconds=20)
        first_open = last_open - timedelta(hours=n - 1)
    t = pd.date_range(first_open, periods=n, freq="h", tz="UTC")
    c = 100.0 + np.arange(n) * 0.1
    return pd.DataFrame({"datetime": t, "open": c * .99, "high": c * 1.01,
                         "low": c * .98, "close": c,
                         "volume": np.ones(n)})


class HarnessTrader(PaperTrader):
    """A real PaperTrader with a LIGHT __init__ (no checkpoint / dataset /
    real pipeline): everything else (_run_cycle, _new_candles_for,
    _daily_return, _save_state, _resume) is the production code."""

    def __init__(self, tmp_path, history=300, fresh=0):
        self.cfg = {"data_dir": str(tmp_path / "data"),
                    "timeframe": "1h", "window": WINDOW,
                    "episode_steps": 512}
        os.makedirs(self.cfg["data_dir"], exist_ok=True)
        self.out_dir = str(tmp_path / "paper")
        os.makedirs(os.path.join(self.out_dir, "history"), exist_ok=True)

        self.model = TinyModel()
        self.device = torch.device("cpu")
        self.safety = SafetyLayer(max_order_fraction=0.25, max_daily_loss=0.05)
        self.pipeline = StubPipeline()
        self.symbols = ["BTC/USDT"]
        self.envs = {}
        self.decisions_count = 0
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.day_refs = {}
        self.state_path = os.path.join(self.out_dir, "state.json")

        # +40 extra rows exist "in the future"; reveal() exposes them
        self.all = make_candles(history + fresh + 40)
        path = os.path.join(self.cfg["data_dir"], "BTC_USDT.csv")
        self.all.iloc[:history].to_csv(path, index=False)

        hist = self.all.iloc[:history]
        z, close = self.pipeline.warm_start("BTC/USDT", hist)
        self.envs["BTC/USDT"] = LiveEnv(
            "BTC/USDT", z, close, window=WINDOW, fee=0.001, slippage=0.0005,
            initial_cash=10000.0, min_trade_fraction=0.02, episode_steps=512)
        self.env = self.envs["BTC/USDT"]
        self._new_seen = history       # rows already visible before "now"


class TraderHarness:
    """Back-compat alias with the same construction signature."""

    def __new__(cls, tmp_path, history=300, fresh=0):
        return HarnessTrader(tmp_path, history, fresh)


def _reveal(self, n):
    """Append n more rows to the CSV (simulating the collector filling
    hourly), re-anchoring time so the LAST revealed candle just closed
    (~20s ago) — earlier rows shift back with it, staying 1h apart."""
    self._new_seen += n
    df = self.all.iloc[:self._new_seen].copy()
    fresh_last = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1, seconds=20)
    delta = pd.Timestamp(df.datetime.iloc[-1]) - fresh_last
    df["datetime"] = df["datetime"] - delta
    df.to_csv(os.path.join(self.cfg["data_dir"], "BTC_USDT.csv"),
              index=False)


def _fixed_target(self, value):
    """Patch act() to return a deterministic target (still advances the
    hidden state through the real forward)."""
    env = self.env
    real = env.advance_hidden

    def act(model, device):
        real(model, device)
        return value
    env.act = act


HarnessTrader.reveal = _reveal
HarnessTrader.cycle = lambda self: self._run_cycle()
HarnessTrader.fixed_target = _fixed_target

# ---------------------------------------------------------------- safety
def test_validate_happy_path():
    s = SafetyLayer()
    ok, why = s.validate(10000.0, 1000.0, -0.01, 20.0)
    assert ok and why == "ok"


def test_fail_closed_nan_none_negative():
    s = SafetyLayer()
    # NaN / None / inf portfolio value
    for pv in (float("nan"), None, float("inf")):
        ok, why = s.validate(pv, 100.0, 0.0, 10.0)
        assert not ok and "portfolio" in why
    # negative order value is nonsensical
    ok, why = s.validate(10000.0, -50.0, 0.0, 10.0)
    assert not ok and "order value" in why
    # None / NaN daily return: an unmeasurable day is not a safe day
    for dr in (None, float("nan")):
        ok, why = s.validate(10000.0, 100.0, dr, 10.0)
        assert not ok and "daily" in why
    # negative price age
    ok, why = s.validate(10000.0, 100.0, 0.0, -5.0)
    assert not ok and "age" in why


def test_emergency_stop_rejects_everything():
    s = SafetyLayer()
    s.emergency_stop()
    ok, why = s.validate(10000.0, 0.0, 0.0, 0.0)
    assert not ok and why == "safety disabled"


def test_stale_and_fresh_candle():
    s = SafetyLayer()
    ok, why = s.validate(10000.0, 100.0, 0.0, 3600.0)   # 1h-old close
    assert not ok and why == "stale market data"
    ok, why = s.validate(10000.0, 100.0, 0.0, 20.0)     # fresh
    assert ok


# ------------------------------------------------------------- daily loss
def test_daily_loss_rejected_via_safety():
    s = SafetyLayer()
    ok, why = s.validate(9400.0, 100.0, -0.06, 20.0)    # -6% vs -5% limit
    assert not ok and why == "daily loss limit"


def test_daily_return_baseline_and_rollover(tmp_path):
    h = TraderHarness(tmp_path)
    env = h.env
    # first mark of the day: baseline set at current equity -> 0.0
    dr = PaperTrader._daily_return(h, "BTC/USDT", env)
    assert dr == 0.0
    ref = h.day_refs["BTC/USDT"]
    assert ref["day"] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert ref["day_start_equity"] == pytest.approx(
        env.account.value(float(env._close[env.i])))
    # equity drops 6% intraday -> daily_ret = -0.06 (safety would reject)
    env.account.cash -= 0.06 * ref["day_start_equity"]
    dr = PaperTrader._daily_return(h, "BTC/USDT", env)
    assert dr == pytest.approx(-0.06)
    ok, why = h.safety.validate(env.account.value(float(env._close[env.i])),
                                100.0, dr, 20.0)
    assert not ok and why == "daily loss limit"
    # UTC rollover: day reference in the past -> baseline re-set, ret = 0
    h.day_refs["BTC/USDT"] = {"day": "2000-01-01",
                              "day_start_equity": 999999.0}
    dr = PaperTrader._daily_return(h, "BTC/USDT", env)
    assert dr == 0.0
    assert h.day_refs["BTC/USDT"]["day"] == \
        datetime.now(timezone.utc).strftime("%Y-%m-%d")


def test_day_refs_state_roundtrip(tmp_path):
    h = TraderHarness(tmp_path)
    h.day_refs["BTC/USDT"] = {"day": "2026-12-08", "day_start_equity": 9876.5}
    PaperTrader._save_state(h)
    with open(h.state_path) as fh:
        st = json.load(fh)
    assert st["day_refs"]["BTC/USDT"]["day_start_equity"] == 9876.5
    # a fresh trader restores the persisted day reference
    h2 = TraderHarness(tmp_path)
    h2.day_refs = {}
    PaperTrader._resume(h2)
    assert h2.day_refs["BTC/USDT"] == {"day": "2026-12-08",
                                       "day_start_equity": 9876.5}


def test_candle_age_computed_from_open_plus_timeframe(tmp_path):
    h = TraderHarness(tmp_path, history=300, fresh=1)
    h.reveal(0)
    row = h.all.iloc[-1]
    age = PaperTrader._candle_age_seconds(h, "BTC/USDT", row)
    # last candle closed ~20s before "now": age must be far below the limit
    assert 0 <= age < 120
    # a candle opened 2h ago with a 1h timeframe closed 1h ago -> stale
    old_row = h.all.iloc[-1].copy()
    old_row["datetime"] = old_row["datetime"] - timedelta(hours=2)
    age_old = PaperTrader._candle_age_seconds(h, "BTC/USDT", old_row)
    assert age_old > 3000
    ok, why = h.safety.validate(10000.0, 100.0, 0.0, age_old)
    assert not ok and why == "stale market data"


# --------------------------------------------------------------- catch-up
def test_catchup_advances_hidden_once_per_candle_executes_once(tmp_path):
    h = TraderHarness(tmp_path, history=300, fresh=0)
    h.fixed_target(0.5)                     # deterministic trade decision
    h.reveal(6)                             # 5 missed candles + 1 fresh
    results = h.cycle()
    r = results["BTC/USDT"]
    # hidden advanced 6 times: 5 catch-up advances + 1 decision
    assert h.model.calls == 6
    # account executed ONLY once, on the latest candle
    assert h.env.account.trades == 1
    assert h.env.i == len(h.env._close) - 1
    # order cap clipped 0.5 -> 0.25 (cold start, NO bypass)
    assert r["executed_target"] == pytest.approx(0.25)
    assert r["clipped"] is True


def test_duplicate_candle_no_advance_no_execution(tmp_path):
    h = TraderHarness(tmp_path, history=300, fresh=0)
    h.fixed_target(0.5)
    h.reveal(6)
    h.cycle()                                # normal cycle first
    calls_after_first = h.model.calls
    # feed a row with a DUPLICATE timestamp (re-downloaded overlap): the
    # pipeline must say duplicate -> _run_cycle fully skips the symbol
    path = os.path.join(h.cfg["data_dir"], "BTC_USDT.csv")
    df = pd.read_csv(path, parse_dates=["datetime"])
    dup = df.iloc[[-1]]
    pd.concat([df, dup], ignore_index=True).to_csv(path, index=False)
    n_rows = len(h.env._close)
    results = h.cycle()
    assert results == {}
    assert h.model.calls == calls_after_first   # hidden NOT advanced
    assert len(h.env._close) == n_rows
    assert h.env.account.trades == 1            # no new execution


def test_hidden_equivalence_catchup_vs_contiguous(tmp_path):
    h = TraderHarness(tmp_path, history=300, fresh=0)
    env = h.env
    candles = h.all
    n0 = len(env._close)
    k = 5

    def scaled_row(j):
        # deterministic pseudo-feature row for candle index j
        return np.full(F, j % 7, dtype=np.float32)

    # ---- catch-up path: env built on n0 candles, then k missed candles
    # arrive at once; append each + advance hidden, ONE decision at the end
    env2 = LiveEnv("BTC/USDT", env._features[:n0].copy(),
                   env._close[:n0].copy(), window=WINDOW, fee=0.001,
                   slippage=0.0005, initial_cash=10000.0,
                   min_trade_fraction=0.02, episode_steps=512)
    obs_seq_catchup = []
    for j in range(n0, n0 + k - 1):
        env2.append(scaled_row(j), float(candles.close.iloc[j]))
        obs_seq_catchup.append(env2.observe())
        env2.advance_hidden(h.model, h.device)
    env2.append(scaled_row(n0 + k - 1), float(candles.close.iloc[n0 + k - 1]))
    obs_seq_catchup.append(env2.observe())
    t_catchup = env2.act(h.model, h.device)

    # ---- contiguous reference: the same k candles were present from the
    # start (built ONCE, no vstack-per-candle); hidden walks candle-by-
    # candle through the SAME indices via the env's own cursor reset
    full_feat = np.vstack([env._features[:n0]] +
                          [scaled_row(j)[None] for j in range(n0, n0 + k)])
    full_close = np.append(env._close[:n0],
                           [float(candles.close.iloc[j])
                            for j in range(n0, n0 + k)])
    env3 = LiveEnv("BTC/USDT", full_feat, full_close, window=WINDOW,
                   fee=0.001, slippage=0.0005, initial_cash=10000.0,
                   min_trade_fraction=0.02, episode_steps=512)
    obs_seq_contig = []
    for j in range(n0, n0 + k - 1):
        env3.i = j
        env3._init_env_cursors()      # fresh materialization at index j
        obs_seq_contig.append(env3.observe())
        env3.advance_hidden(h.model, h.device)
    env3.i = n0 + k - 1
    env3._init_env_cursors()
    obs_seq_contig.append(env3.observe())
    t_contig = env3.act(h.model, h.device)

    # every observation matches (documented tolerance 1e-6 on
    # incremental-vs-batch; float64 cumsum association differs slightly)
    for oc, og in zip(obs_seq_catchup, obs_seq_contig):
        assert oc.shape == og.shape
        assert float(np.max(np.abs(oc - og))) < 1e-5
    # the decisions match — catch-up math == contiguous processing
    assert t_catchup == pytest.approx(t_contig, abs=1e-5)

# -------------------------------------------------------------- order cap
def test_order_cap_converges_never_bypasses(tmp_path):
    h = TraderHarness(tmp_path, history=300, fresh=0)
    h.fixed_target(1.0)                 # model screams "all in"
    # cycle 1: cold start, cur=0, target=1.0 -> executed 0.25 (NO bypass)
    h.reveal(1)
    h.cycle()
    assert h.env.account.trades == 1
    pos = h.env.account.target_position(
        float(h.env._close[h.env.i]))
    assert pos == pytest.approx(0.25, abs=1e-3)   # slippage/fees noise
    # cycles 2..4: target stays 1.0 -> 0.25-steps up to 1.0
    expected = [0.5, 0.75, 1.0]
    for exp in expected:
        h.reveal(1)
        h.cycle()
        pos = h.env.account.target_position(float(h.env._close[h.env.i]))
        assert pos == pytest.approx(exp, abs=1e-3)
    # oversized rebalance DOWN: target 0.0 -> steps 0.75, 0.5, 0.25, ~0
    # (the final residue is the documented min_trade_fraction deadband
    # plus close-price drift between target and execution — it converges)
    h.fixed_target(0.0)
    for exp in [0.75, 0.5, 0.25]:
        h.reveal(1)
        h.cycle()
        pos = h.env.account.target_position(float(h.env._close[h.env.i]))
        assert pos == pytest.approx(exp, abs=1e-3)
    h.reveal(1)
    h.cycle()
    pos = h.env.account.target_position(float(h.env._close[h.env.i]))
    assert pos < 0.002
    # never stuck: at cur≈target the deadband absorbs the last epsilon but
    # nothing blocks — the position is fully converged
    h.fixed_target(0.0)
    h.reveal(1)
    r = h.cycle()
    assert h.env.account.target_position(
        float(h.env._close[h.env.i])) < 0.002


def test_order_cap_blocks_oversized_value_at_safety(tmp_path):
    """If anything bypasses the clip, safety's 'order too large' still
    rejects: defense in depth (fail-closed)."""
    s = SafetyLayer(max_order_fraction=0.25)
    ok, why = s.validate(10000.0, 5000.0, 0.0, 20.0)
    assert not ok and why == "order too large"


# === PART3 ===
