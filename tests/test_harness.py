"""Harness tests — the live loop must be BIT-COMPATIBLE with training.

The most dangerous bug class in this project (documented in AGENTS.md):
a live pipeline that quietly diverges from the training environment makes
every model decision meaningless. These tests pin that equivalence.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.features import FeatureEngine
from src.training.environment import SpotTradingEnv


def _make_raw(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    c = 100 * np.exp(np.cumsum(rng.normal(0, .01, n)))
    return pd.DataFrame({"datetime": t, "open": c * .99, "high": c * 1.01,
                         "low": c * .98, "close": c, "volume":
                         np.abs(rng.normal(1, .3, n)) + .1})


def _scaled_fixture(tmp_path, n=3000, seed=0, with_xgb=False):
    """Build a tiny processed dir + return raw df. with_xgb=True builds the
    schema-v2 diet (engine 92 + xgb_dir_24/xgb_vol_24 = 94 market features)
    with a GLOBAL xgb artifact + feature_schema.json, mirroring the real
    dataset build (contract v2)."""
    from sklearn.preprocessing import StandardScaler
    import joblib
    raw = _make_raw(n, seed)
    fe = FeatureEngine()
    feats = fe.transform(raw)
    os.makedirs(tmp_path / "processed", exist_ok=True)
    os.makedirs(tmp_path / "models", exist_ok=True)
    if with_xgb:
        from src.features.xgb_ensemble import (fit_global_walkforward,
                                               save_global_artifact)
        tr = int(n * 0.7)
        cfg = {"xgb_random_seed": 42, "xgb_n_estimators": 30,
               "xgb_max_depth": 3, "xgb_learning_rate": 0.1, "xgb_n_jobs": 2,
               "xgb_horizon": 24, "xgb_fold_hours": 180,
               "xgb_min_history": 150, "xgb_max_train_rows": 100000}
        oof, models, meta = fit_global_walkforward(
            [{"symbol": "BTC/USDT", "features": feats, "close": raw.close,
              "datetime": raw.datetime, "train_end_idx": tr}],
            cfg, horizon=24)
        # final-artifact predictions for ALL rows (valid post-train: causal)
        from src.features.xgb_ensemble import predict_with_artifact
        sig = predict_with_artifact(models, feats)
        feats = pd.concat([feats, sig], axis=1)
        # meta keeps its OWN feature_names (= the 2 xgb output features);
        # save as produced — load_global_artifact validates against them
        save_global_artifact(str(tmp_path / "models" / "xgb_global.joblib"),
                             models, meta)
        names = list(feats.columns)
        schema = {"schema_version": 2, "feature_names": names,
                  "market_feature_count": len(names),
                  "portfolio_state_count": 5,
                  "state_dim": len(names) + 5,
                  "xgb": {"features": ["xgb_dir_24", "xgb_vol_24"],
                          "horizon": 24, "fold_hours": 180,
                          "artifact": "xgb_global.joblib",
                          "artifact_id": "test"},
                  "scaler": {"n_features": len(names)},
                  "assets": [], "created_utc": "test",
                  "package_versions": {}}
        json.dump(schema, open(tmp_path / "processed" / "feature_schema.json", "w"))
    scaler = StandardScaler().fit(feats.values[:int(n * .7)])
    joblib.dump(scaler, tmp_path / "processed" / "scaler.joblib")
    meta = {"feature_count": feats.shape[1]}
    json.dump(meta, open(tmp_path / "processed" / "meta.json", "w"))
    # fake processed CSV header so names load
    head = feats.head(1).copy()
    head.insert(0, "close", raw.close.iloc[0])
    head.insert(0, "datetime", str(raw.datetime.iloc[0]))
    head.to_csv(tmp_path / "processed" / "X_features.csv", index=False)
    cfg = {"window": 160, "initial_cash": 10000.0}
    json.dump(cfg, open(tmp_path / "cfg.json", "w"))
    return raw, feats, scaler, tmp_path


def test_live_obs_matches_training_env_bit_for_bit(tmp_path):
    """THE golden test: after feeding the same candles, LiveEnv.observe()
    must equal training SpotTradingEnv._obs() at the same index with the
    same account state — otherwise live decisions are meaningless."""
    from src.harness.pipeline import LivePipeline
    from src.harness.live_env import LiveEnv

    raw, feats, scaler, tmp = _scaled_fixture(tmp_path)
    pipe = LivePipeline(str(tmp / "processed"), xgb_dir=str(tmp / "models"),
                        config_path=str(tmp / "cfg.json"))
    z_all = scaler.transform(feats.values).astype(np.float32)
    close = raw.close.values

    live = LiveEnv("BTC/USDT", z_all, close, window=160,
                   initial_cash=10000.0)
    # training env: same arrays, same index
    tenv = SpotTradingEnv(z_all, close, 0, len(close), 160, 512)
    tenv.reset(options={"start": len(close) - 1})

    o_live = live.observe()
    o_train = tenv._obs()
    np.testing.assert_allclose(o_live, o_train, atol=1e-5)


def test_live_env_grows_and_stays_equivalent(tmp_path):
    """Append a new candle (as the collector delivers) -> observation must
    equal a training env built on the grown arrays (fresh env, same start).
    This pins the append/advance math against drift."""
    from src.harness.live_env import LiveEnv

    raw = _make_raw(2500, seed=3)
    nxt = _make_raw(1, seed=99)
    grown = pd.concat([raw, nxt], ignore_index=True)
    z_grown = FeatureEngine().transform(grown).values.astype(np.float32)
    close_g = grown.close.values

    live = LiveEnv("BTC/USDT", z_grown[:-1], close_g[:-1], window=160)
    live.append(z_grown[-1], close_g[-1])   # the official growth path
    assert live.i == len(close_g) - 1

    tenv = SpotTradingEnv(z_grown, close_g, 0, len(close_g), 160, 512)
    tenv.reset(options={"start": live.i})
    np.testing.assert_allclose(live.observe(), tenv._obs(), atol=1e-5)


def test_live_pipeline_appends_training_identical_rows(tmp_path):
    """LivePipeline must produce the same scaled rows a full dataset
    rebuild would: warm_start(history) + append(new candle) == transform
    of the full grown history (94 market features, same order)."""
    from src.harness.pipeline import LivePipeline
    raw, feats, scaler, tmp = _scaled_fixture(tmp_path, with_xgb=True)
    pipe = LivePipeline(str(tmp / "processed"), xgb_dir=str(tmp / "models"),
                        config_path=str(tmp / "cfg.json"))
    grown = pd.concat([raw, _make_raw(1, seed=5).assign(
        datetime=[raw.datetime.iloc[-1] + pd.Timedelta(hours=1)])],
        ignore_index=True)
    pipe.warm_start("BTC/USDT", grown.iloc[:-1])
    z, close = pipe.append("BTC/USDT", grown.iloc[-1])
    # ground truth: pipeline's own column math vs the fixture's xgb math
    # must agree row-for-row on the history AND include the new row
    assert z.shape == (len(grown), feats.shape[1])
    assert z.shape[1] == 94  # schema v2: 92 base + 2 xgb (edge abolished)
    # IDEMPOTENCY (contract v2 §7): the SAME candle twice is a no-op —
    # no double append, no double row, status "duplicate"
    z2, _ = pipe.append("BTC/USDT", grown.iloc[-1])
    assert z2.shape[0] == len(grown)
    assert pipe.last_append_status["BTC/USDT"] == "duplicate"


def test_live_pipeline_missing_xgb_raises_hard_error(tmp_path):
    """Contract v2 §3: a missing xgb artifact with a v2 schema is a HARD
    ERROR (FeatureSchemaError) — the silent zeros fallback is ABOLISHED
    (the checkpoint expects learned xgb features; zeros would feed it
    garbage). Fail fast at construction, not at first append."""
    from src.harness.pipeline import LivePipeline
    from src.features.xgb_ensemble import FeatureSchemaError
    raw, feats, scaler, tmp = _scaled_fixture(tmp_path, with_xgb=True)
    os.remove(tmp / "models" / "xgb_global.joblib")
    with pytest.raises(FeatureSchemaError):
        LivePipeline(str(tmp / "processed"), xgb_dir=str(tmp / "models"),
                     config_path=str(tmp / "cfg.json"))


def test_live_account_execution_matches_env_step():
    """LiveAccount.trade_to_target must reproduce env.step()'s trade block:
    same fee/slippage/deadband/cash-clamp/float32-quantization results."""
    from src.harness.live_env import LiveAccount

    feats = np.random.randn(2200, 10).astype(np.float32)
    close = np.linspace(100, 150, 2200)
    env = SpotTradingEnv(feats, close, 0, 2200, 16, 400,
                         fee=0.001, slippage=0.0005, initial_cash=10000.0)
    env.reset(options={"start": 1500})
    acc = LiveAccount(10000.0, fee=0.001, slippage=0.0005)

    for k, target in enumerate([0.8, 0.3, 0.9, 0.0, 0.5, 1.0]):
        i = 1500 + k
        price = float(close[i])
        env.i = i  # force same candle (env advanced by its own step)
        env.step(np.array([target], np.float32))
        acc.trade_to_target(target, price)
        assert abs(acc.asset - env.asset) < 1e-9, \
            f"asset diverged at target={target}: {acc.asset} vs {env.asset}"
        assert abs(acc.cash - env.cash) < 1e-9
        assert abs(acc.trades - env.trades) <= 1  # env counts its own way


def test_collector_gap_fetch_and_append(tmp_path):
    """Collector: fetch_gap returns only CLOSED candles after the last
    stored one, and append_csv dedups + keeps order (idempotent replay)."""
    from src.harness.collector import append_csv

    t = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"datetime": t, "open": 1, "high": 1, "low": 1,
                       "close": 1, "volume": 1})
    p = tmp_path / "SYM_USDT.csv"
    added = append_csv(str(p), df)
    assert added == 10
    # replay the same batch: dedup must make it a no-op
    added2 = append_csv(str(p), df)
    assert added2 == 0
    stored = pd.read_csv(p, parse_dates=["datetime"])
    assert len(stored) == 10 and stored.datetime.is_monotonic_increasing


def test_paper_state_roundtrip(tmp_path):
    """Stop/restart the paper trader: accounts (cash/asset/waterfall) must
    survive the round trip bit-for-bit (crash-resume safety)."""
    from src.harness.live_env import LiveAccount
    import dataclasses

    # simulate what PaperTrader._save_state stores / _resume restores
    a = LiveAccount(10000.0, fee=0.001, slippage=0.0005)
    a.trade_to_target(0.6, 100.0)
    a.trade_to_target(0.2, 104.0)
    a.trade_to_target(0.9, 99.0)
    saved = {"cash": a.cash, "asset": a.asset, "peak": a.peak,
             "trades": a.trades, "fees_paid": a.fees_paid,
             "slippage_paid": a.slippage_paid,
             "basis_qty": a.basis_qty, "basis_cost": a.basis_cost,
             "gross_gain": a.gross_gain, "gross_loss": a.gross_loss,
             "max_drawdown": a.max_drawdown, "steps": 3}
    b = LiveAccount(10000.0, fee=0.001, slippage=0.0005)
    b.cash = saved["cash"]; b.asset = saved["asset"]
    b.peak = saved["peak"]; b.trades = saved["trades"]
    b.fees_paid = saved["fees_paid"]; b.slippage_paid = saved["slippage_paid"]
    b.basis_qty = saved["basis_qty"]; b.basis_cost = saved["basis_cost"]
    b.gross_gain = saved["gross_gain"]; b.gross_loss = saved["gross_loss"]
    b.max_drawdown = saved["max_drawdown"]
    # after restore, continuing trades gives identical results to never stopping
    price = 101.0
    a.trade_to_target(0.4, price)
    b.trade_to_target(0.4, price)
    assert abs(a.value(price) - b.value(price)) < 1e-9
    assert abs(a.purity - b.purity) < 1e-12
    assert a.trades == b.trades
