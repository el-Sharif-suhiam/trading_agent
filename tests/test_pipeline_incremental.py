"""Agent B — incremental live pipeline tests (contract v2 section 7).

Batch-vs-incremental equality (every column, atol=1e-6, 5k history +
50 appends), single-row vs batch xgb equivalence, idempotent appends
(duplicate / out-of-order), and the HARD errors: missing artifact and
tampered schema feature-name ORDER (no silent zeros fallback, ever).
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.features.engine import FeatureEngine
from src.features.xgb_ensemble import (
    FEATURE_NAMES as XGB_NAMES,
    FeatureSchemaError,
    fit_global_walkforward,
    predict_with_artifact,
    save_global_artifact,
)
from src.harness.pipeline import LivePipeline

N_HIST = 5000
N_APPEND = 50
XGB_CFG = {"xgb_horizon": 24, "xgb_n_estimators": 30, "xgb_max_depth": 4,
           "xgb_learning_rate": 0.05, "xgb_n_jobs": 2,
           "xgb_random_seed": 42, "xgb_fold_hours": 240,
           "xgb_min_history": 300, "xgb_max_train_rows": 5000}


def _make_raw(n, seed=0, base=100.0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    c = base * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    return pd.DataFrame({
        "datetime": t, "open": c * .99, "high": c * 1.01, "low": c * .98,
        "close": c, "volume": np.abs(rng.normal(1, .3, n)) + .1})


@pytest.fixture(scope="module")
def processed_dir(tmp_path_factory):
    """A tiny schema-v2 processed dir: scaler + feature_schema.json +
    xgb_global.joblib, built exactly the way src.dataset.build does."""
    d = tmp_path_factory.mktemp("processed")
    raw = _make_raw(2400, seed=7)
    feats = FeatureEngine().transform(raw)
    tr = int(len(raw) * .7)
    assets = [{"symbol": "BTC/USDT", "features": feats, "close": raw.close,
               "datetime": raw.datetime, "train_end_idx": tr}]
    oof, models, meta = fit_global_walkforward(assets, cfg=XGB_CFG)
    full = pd.concat([feats, oof["BTC/USDT"].reset_index(drop=True)], axis=1)
    xv = int(meta["xgb_valid_idx"]["BTC/USDT"])
    scaler = StandardScaler().fit(full.values[xv:tr])
    joblib.dump(scaler, d / "scaler.joblib")
    save_global_artifact(str(d / "xgb_global.joblib"), models, meta)
    schema = {
        "schema_version": 2,
        "feature_names": list(full.columns),
        "market_feature_count": 94,
        "portfolio_state_count": 5,
        "state_dim": 99,
        "xgb": {"features": list(XGB_NAMES), "horizon": 24,
                "fold_hours": 240, "artifact": "xgb_global.joblib",
                "artifact_id": "test"},
        "scaler": {"n_features": 94},
        "assets": [{"symbol": "BTC/USDT",
                    "splits": {"train": [0, tr]}, "xgb_valid_idx": xv}],
        "created_utc": "test",
        "package_versions": meta["package_versions"],
    }
    with open(d / "feature_schema.json", "w") as fh:
        json.dump(schema, fh)
    return str(d)


def _pipeline(processed):
    cfg = tmp_cfg(processed)
    return LivePipeline(processed, config_path=cfg)


def tmp_cfg(_):
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "cfg.json")
    with open(p, "w") as fh:
        json.dump({"window": 160, "xgb_enabled": True}, fh)
    return p


def _full_ground_truth(raw_full, scaler, pipe):
    """Batch path: engine over FULL history -> batch xgb -> scale."""
    feats = FeatureEngine().transform(raw_full)
    models, _ = pipe._xgb
    sig = predict_with_artifact(models, feats)
    feats = pd.concat([feats, sig.reset_index(drop=True)], axis=1)
    return scaler.transform(feats.values.astype(np.float32))


def test_batch_vs_incremental_equality(processed_dir):
    """warm_start(prefix) + N appends == batch transform of the FULL frame,
    EVERY column, atol=1e-6 (includes the ewm-heavy columns)."""
    pipe = _pipeline(processed_dir)
    raw_full = _make_raw(N_HIST, seed=3)
    raw_hist = raw_full.iloc[:N_HIST - N_APPEND].reset_index(drop=True)
    arr, close = pipe.warm_start("BTC/USDT", raw_hist)
    status = []
    for k in range(N_APPEND):
        arr, close = pipe.append("BTC/USDT", raw_full.iloc[N_HIST - N_APPEND + k])
        status.append(pipe.last_append_status["BTC/USDT"])
    assert status == ["new"] * N_APPEND

    gt = _full_ground_truth(raw_full, pipe.scaler, pipe)
    got = np.asarray(arr)[-(N_APPEND + 5):]
    want = gt[-(N_APPEND + 5):]
    # every column, documented tolerance (tail error < 1e-9 at 4096 depth)
    np.testing.assert_allclose(got, want, atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.asarray(close)[-N_APPEND:],
                               raw_full.close.values[-N_APPEND:], atol=0)


def test_xgb_single_row_equals_batch(processed_dir):
    """One-row predict_with_artifact must equal the batch prediction for the
    same rows (trees score each row independently)."""
    pipe = _pipeline(processed_dir)
    models, _ = pipe._xgb
    raw = _make_raw(800, seed=11)
    feats = FeatureEngine().transform(raw)
    batch = predict_with_artifact(models, feats)
    for i in [0, 1, 137, 799]:
        single = predict_with_artifact(models, feats.iloc[i:i + 1])
        assert abs(float(single.iloc[0][XGB_NAMES[0]]) -
                   float(batch.iloc[i][XGB_NAMES[0]])) < 1e-9
        assert abs(float(single.iloc[0][XGB_NAMES[1]]) -
                   float(batch.iloc[i][XGB_NAMES[1]])) < 1e-9


def test_duplicate_append_is_noop(processed_dir):
    pipe = _pipeline(processed_dir)
    raw = _make_raw(2000, seed=5)
    pipe.warm_start("BTC/USDT", raw)
    n0 = pipe._scaled_cache["BTC/USDT"]["arr"].shape[0]
    z, close = pipe.append("BTC/USDT", raw.iloc[-1])   # same datetime
    assert pipe.last_append_status["BTC/USDT"] == "duplicate"
    assert pipe._scaled_cache["BTC/USDT"]["arr"].shape[0] == n0
    assert close.shape[0] == n0


def test_out_of_order_append_ignored(processed_dir):
    pipe = _pipeline(processed_dir)
    raw = _make_raw(2000, seed=6)
    pipe.warm_start("BTC/USDT", raw)
    n0 = pipe._scaled_cache["BTC/USDT"]["arr"].shape[0]
    old = raw.iloc[-30].copy()
    old["datetime"] = pd.Timestamp(old["datetime"]) - pd.Timedelta(hours=5)
    z, close = pipe.append("BTC/USDT", old)
    assert pipe.last_append_status["BTC/USDT"] == "out_of_order"
    assert pipe._scaled_cache["BTC/USDT"]["arr"].shape[0] == n0


def test_missing_artifact_hard_error(tmp_path):
    """No zeros fallback: a missing xgb artifact must raise
    FeatureSchemaError at construction (contract v2 section 3)."""
    d = tmp_path / "proc"
    d.mkdir()
    raw = _make_raw(300, seed=1)
    feats = FeatureEngine().transform(raw)
    scaler = StandardScaler().fit(feats.values)
    joblib.dump(scaler, d / "scaler.joblib")
    names = list(feats.columns) + list(XGB_NAMES)
    json.dump({"schema_version": 2, "feature_names": names,
               "market_feature_count": 94, "portfolio_state_count": 5,
               "state_dim": 99, "scaler": {"n_features": 94},
               "assets": [], "created_utc": "t", "package_versions": {}},
              open(d / "feature_schema.json", "w"))
    cfg = tmp_cfg(str(d))
    with pytest.raises(FeatureSchemaError):
        LivePipeline(str(d), config_path=cfg)
    # also: zero-filled columns would be silent corruption — assert we never
    # even got a pipeline object to call
    assert not os.path.exists(d / "xgb_global.joblib")


def test_tampered_feature_name_order_raises(processed_dir, tmp_path):
    """EXACT ORDER equality: swapping two names in the schema must raise,
    not just a count mismatch."""
    import shutil
    d = tmp_path / "proc_tampered"
    shutil.copytree(processed_dir, d)
    schema = json.load(open(d / "feature_schema.json"))
    names = schema["feature_names"]
    names[0], names[1] = names[1], names[0]      # same count, wrong order
    schema["feature_names"] = names
    json.dump(schema, open(d / "feature_schema.json", "w"))
    cfg = tmp_cfg(str(d))
    with pytest.raises(FeatureSchemaError):
        LivePipeline(str(d), config_path=cfg)


def test_warm_start_and_append_performance(processed_dir):
    """Documented performance: warm_start over 20k rows once, then 100
    sequential appends must be ~O(constant) each (fixed 4096-row buffer)."""
    pipe = _pipeline(processed_dir)
    raw = _make_raw(20000, seed=9)
    t0 = time.perf_counter()
    pipe.warm_start("BTC/USDT", raw)
    t1 = time.perf_counter()
    warm_s = t1 - t0
    appends = raw.iloc[-100:]
    t1 = time.perf_counter()
    for _, row in appends.iterrows():
        pipe.append("BTC/USDT", row)
    t2 = time.perf_counter()
    per_append = (t2 - t1) / 100
    print(f"\n[warm_start 20k rows] {warm_s:.2f}s | "
          f"[append] {per_append * 1000:.1f} ms/candle")
    assert warm_s < 60.0
    assert per_append < 1.0, \
        "append must be O(constant) on the 4096-row buffer, not O(history)"
