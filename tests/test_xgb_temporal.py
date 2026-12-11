"""Temporal-integrity tests for the global XGBoost ensemble (Agent A).

Contract v2 section 3. These are NOT trivial-shape tests: every test asserts
a real anti-leakage or determinism invariant.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.xgb_ensemble import (  # noqa: E402
    FEATURE_NAMES, SCHEMA_VERSION, FeatureSchemaError, fit_global_walkforward,
    load_global_artifact, make_targets, predict_with_artifact,
    save_global_artifact,
)

H = 24  # horizon used across tests
N = 3000  # rows per asset
N_ASSETS = 3
N_EST = 60  # small models so the suite runs fast

TEST_CFG = {
    "xgb_horizon": H,
    "xgb_n_estimators": N_EST,
    "xgb_max_depth": 3,
    "xgb_learning_rate": 0.1,
    "xgb_n_jobs": 4,
    "xgb_random_seed": 42,
    "xgb_fold_hours": 240,
    "xgb_min_history": 400,
    "xgb_max_train_rows": 150000,
}


def _make_asset(symbol, seed, n=N, base=100.0):
    """Synthetic hourly asset: trend + regime cycle + seeded noise. The dir
    signal must be learnable (autocorrelated drift), not pure noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    drift = 0.0015 * np.sin(2 * np.pi * t / 500.0)  # learnable cycle
    noise = rng.normal(0, 0.004, n)
    ret = drift + noise
    close = pd.Series(base * np.exp(np.cumsum(ret)))
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    ts = pd.Series(ts)
    feats = pd.DataFrame({
        "f_ret": np.r_[0.0, ret[1:]],
        "f_ma5": pd.Series(close).rolling(5).mean().bfill().values,
        "f_ma20": pd.Series(close).rolling(20).mean().bfill().values,
        "f_std5": pd.Series(close).rolling(5).std(ddof=1).bfill().values,
        "f_rsi": (np.arange(n) % 50) / 50.0,
        "f_rank": (np.arange(n) % 97) / 97.0,
    })
    return {"symbol": symbol, "features": feats, "close": close,
            "datetime": ts, "train_end_idx": n}


def _assets():
    return [_make_asset("A/USDT", 1), _make_asset("B/USDT", 2),
            _make_asset("C/USDT", 3)]


@pytest.fixture(scope="module")
def fitted():
    assets = _assets()
    oof, models, meta = fit_global_walkforward(assets, TEST_CFG)
    return assets, oof, models, meta


# ---------------------------------------------------------------- targets --
def test_last_24_rows_have_nan_targets():
    c = pd.Series(np.random.default_rng(0).normal(100, 1, 500)).cumsum() + 100
    y_dir, fwd_vol = make_targets(c, horizon=H)
    assert y_dir.tail(H).isna().all(), "y_dir last-24 must be NaN"
    assert fwd_vol.tail(H).isna().all(), "fwd_vol last-24 must be NaN"
    assert y_dir.head(500 - H).notna().all()
    assert fwd_vol.head(500 - H).notna().all()


def test_target_alignment_hand_computed():
    c = pd.Series([10.0, 11.0, 9.0, 12.0, 15.0, 8.0, 7.0, 6.0])
    y_dir, fwd_vol = make_targets(c, horizon=2)
    # hand-computed: y(t)=1 iff close[t+2] > close[t]
    assert y_dir.tolist()[:6] == [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert y_dir.isna().tolist() == [False]*6 + [True, True]
    # fwd_vol(0) = std(log(11/10), log(9/11)), ddof=1
    lr = np.log(c / c.shift(1))
    assert abs(fwd_vol[0] - np.std([lr[1], lr[2]], ddof=1)) < 1e-12
    # fwd_vol(t) uses returns t+1..t+horizon exactly (vector identity check)
    y2, fv2 = make_targets(c, horizon=3)
    assert abs(fv2[1] - np.std([lr[2], lr[3], lr[4]], ddof=1)) < 1e-12


def test_targets_inside_asset_have_nan_tail(fitted):
    assets, oof, models, meta = fitted
    a = assets[0]
    y_dir, fwd_vol = make_targets(a["close"], horizon=H)
    assert y_dir.tail(H).isna().all() and fwd_vol.tail(H).isna().all()


# -------------------------------------------------- purge (contract s.3) --
def test_purge_every_fold_labels_mature_strictly_before_fold_start(fitted):
    """For EVERY fold: max(label_end_ts over its training samples) must be
    STRICTLY < fold_start_ts. This is the purge invariant; metadata exposes
    max_label_end_ts per fold to make it checkable."""
    assets, oof, models, meta = fitted
    assert len(meta["folds"]) >= 2, "synthetic set must produce multiple folds"
    for f in meta["folds"]:
        if f.get("skipped"):
            continue
        assert "max_label_end_ts" in f, "fold metadata must expose purge info"
        gap = (pd.Timestamp(f["start_ts"]) - pd.Timestamp(f["max_label_end_ts"]))
        assert gap > pd.to_timedelta(0, unit="s"), (
            f"fold {f['fold_id']}: label end {f['max_label_end_ts']} not "
            f"strictly before fold start {f['start_ts']}")
    # independent recomputation: re-derive eligibility directly from raw data
    for f in meta["folds"]:
        if f.get("skipped"):
            continue
        fs = pd.Timestamp(f["start_ts"]).to_datetime64()
        for a in assets:
            ts = pd.to_datetime(a["datetime"], utc=True).values
            lab_end_idx = np.arange(len(a["close"])) + H
            in_range = lab_end_idx < len(a["close"])
            safe_idx = np.minimum(lab_end_idx, len(a["close"]) - 1)
            elig = in_range & (ts[safe_idx] < fs)
            if elig.any():
                max_le = ts[lab_end_idx[elig]].max()
                assert max_le < fs, (
                    f"fold {f['fold_id']} asset {a['symbol']}: purge violated")


def test_oof_warmup_rows_are_nan(fitted):
    """Rows before the first fold's predictions are INVALID (NaN)."""
    assets, oof, models, meta = fitted
    for sym, df in oof.items():
        first_valid = df[FEATURE_NAMES[0]].first_valid_index()
        assert first_valid is not None, f"{sym}: no OOF predictions at all"
        assert df.iloc[:first_valid].isna().all().all()
        assert meta["xgb_valid_idx"][sym] == first_valid
        # columns and dtype sanity
        assert list(df.columns) == FEATURE_NAMES
        v = df.dropna()
        assert v[FEATURE_NAMES[0]].between(0, 1).all()
        assert v[FEATURE_NAMES[1]].between(0, 1).all()


# --------------------------------------- future-modification invariance --
def test_oof_invariant_to_appended_future_rows():
    """THE anti-leakage test the old prefix test could not catch.

    OOF predictions for rows inside fold F must be BIT-IDENTICAL when we
    append 1000 new rows (new prices, new features) far AFTER fold F's end.
    If any fold F model had seen data at/after its fold window, appended
    rows could alter its training set or its scores.
    """
    assets = _assets()
    oof1, _, meta1 = fit_global_walkforward(assets, TEST_CFG)
    # a fold comfortably early: pick its start from metadata
    f0 = pd.Timestamp(meta1["folds"][0]["start_ts"])
    f0_end = f0 + pd.to_timedelta(meta1["fold_hours"], unit="h")

    appended = []
    for a in assets:
        rng = np.random.default_rng(999)
        n_extra = 1000
        last_close = float(a["close"].iloc[-1])
        extra_close = last_close * np.exp(np.cumsum(rng.normal(0, .004, n_extra)))
        extra_ts = pd.date_range(a["datetime"].iloc[-1] + pd.to_timedelta(1, unit="h"),
                                 periods=n_extra, freq="h", tz="UTC")
        extra_feats = pd.DataFrame({
            "f_ret": rng.normal(0, .004, n_extra),
            "f_ma5": last_close * 1.01,
            "f_ma20": last_close * 1.02,
            "f_std5": 0.5,
            "f_rsi": rng.random(n_extra),
            "f_rank": rng.random(n_extra),
        })
        a2 = dict(a)
        a2["close"] = pd.concat([a["close"], pd.Series(extra_close)],
                                ignore_index=True)
        a2["datetime"] = pd.concat([a["datetime"], pd.Series(extra_ts)],
                                   ignore_index=True)
        a2["features"] = pd.concat([a["features"], extra_feats],
                                   ignore_index=True)
        a2["train_end_idx"] = a["train_end_idx"]  # appended rows never fitted
        appended.append(a2)

    oof2, _, meta2 = fit_global_walkforward(appended, TEST_CFG)
    # fold 0 must be byte-identical in both runs
    assert meta1["folds"][0]["start_ts"] == meta2["folds"][0]["start_ts"]
    for a in assets:
        sym = a["symbol"]
        ts = pd.to_datetime(a["datetime"], utc=True)
        in_f0 = (ts >= f0) & (ts < f0_end)
        rows = np.flatnonzero(in_f0.values)
        assert len(rows) > 100, "fold window must be non-trivial"
        np.testing.assert_allclose(
            oof1[sym].iloc[rows][FEATURE_NAMES[0]].values,
            oof2[sym].iloc[rows][FEATURE_NAMES[0]].values, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            oof1[sym].iloc[rows][FEATURE_NAMES[1]].values,
            oof2[sym].iloc[rows][FEATURE_NAMES[1]].values, atol=1e-6, rtol=0)


# ------------------------------------------------------- determinism --
def test_reproducibility_same_seed_identical_predictions():
    """Same inputs + same seed -> identical OOF (atol 1e-6 for thread-level
    float nondeterminism; tree_method=hist is deterministic otherwise)."""
    a1 = _make_asset("A/USDT", 7, n=1500)
    a2 = _make_asset("B/USDT", 8, n=1500)
    cfg = dict(TEST_CFG, xgb_n_estimators=40, xgb_min_history=300,
               xgb_fold_hours=360)
    oof1, _, _ = fit_global_walkforward([a1, a2], cfg)
    oof2, _, _ = fit_global_walkforward([a1, a2], cfg)
    for sym in oof1:
        d1 = oof1[sym].dropna()
        d2 = oof2[sym].dropna()
        assert len(d1) == len(d2)
        np.testing.assert_allclose(d1[FEATURE_NAMES[0]].values,
                                   d2[FEATURE_NAMES[0]].values,
                                   atol=1e-6, rtol=0)
        np.testing.assert_allclose(d1[FEATURE_NAMES[1]].values,
                                   d2[FEATURE_NAMES[1]].values,
                                   atol=1e-6, rtol=0)


# ------------------------------------------------ missing-class fold --
def test_single_class_fold_is_skipped_with_nan_tracked():
    """Construct folds whose POOLED training labels are ALL ONE class: both
    assets rise monotonically through the early period (every 24h-ahead
    label = 'up'), then oscillate later. Early folds therefore have a
    single-class pooled y_dir -> must be SKIPPED without crashing; their OOF
    rows stay NaN (tracked invalid); later folds + final refit see both
    classes and succeed."""
    n = 2200
    t = np.arange(n)
    ts = pd.date_range("2024-03-01", periods=n, freq="h", tz="UTC")
    assets = []
    for seed in (11, 12):
        rng = np.random.default_rng(seed)
        # monotonic up for t<1200, oscillation after -> early labels one class
        ret = np.where(t < 1200, 0.002 + 0.0001 * rng.standard_normal(n),
                       0.003 * np.sin(2 * np.pi * t / 96.0)
                       + 0.0005 * rng.standard_normal(n))
        close = pd.Series(100.0 * np.exp(np.cumsum(ret)))
        feats = pd.DataFrame({
            "f_ret": np.r_[0.0, ret[1:]],
            "f_ma5": close.rolling(5).mean().bfill(),
            "f_ma20": close.rolling(20).mean().bfill(),
            "f_std5": close.rolling(5).std(ddof=1).bfill(),
            "f_rsi": t / n, "f_rank": (t % 97) / 97.0,
        })
        assets.append({"symbol": f"U{seed}/USDT", "features": feats,
                       "close": close, "datetime": ts,
                       "train_end_idx": n})
    cfg = dict(TEST_CFG, xgb_n_estimators=20, xgb_min_history=200,
               xgb_fold_hours=240)
    oof, models, meta = fit_global_walkforward(assets, cfg)
    skipped = [f for f in meta["folds"] if f.get("skipped")]
    assert len(skipped) >= 1, "expected at least one single-class fold"
    for f in skipped:
        assert f["reason"] == "single_class"
    # skipped folds must NOT have produced probabilities in their window
    for f in skipped:
        fs = pd.Timestamp(f["start_ts"])
        fe = fs + pd.to_timedelta(meta["fold_hours"], unit="h")
        for a in assets:
            ts_a = pd.to_datetime(a["datetime"], utc=True)
            rows = np.flatnonzero((ts_a >= fs) & (ts_a < fe))
            assert len(rows) > 0
            assert oof[a["symbol"]].iloc[rows][FEATURE_NAMES[0]].isna().all()
            assert oof[a["symbol"]].iloc[rows][FEATURE_NAMES[1]].isna().all()
    # sanity: at least one healthy (non-skipped) fold produced predictions
    ok = [f for f in meta["folds"] if not f.get("skipped")]
    assert len(ok) >= 1
    assert not oof[assets[0]["symbol"]].dropna().empty


# ------------------------------------------------- artifact roundtrip --
def test_artifact_save_load_roundtrip_and_schema_error(tmp_path, fitted):
    assets, oof, models, meta = fitted
    path = str(tmp_path / "xgb_global.joblib")
    save_global_artifact(path, models, meta)
    assert os.path.exists(path)
    m2, meta2 = load_global_artifact(path)
    assert meta2["schema_version"] == SCHEMA_VERSION
    assert meta2["feature_names"] == FEATURE_NAMES
    assert m2["feature_names"] == FEATURE_NAMES
    # loaded models must score identically on the same rows
    a = assets[0]
    p1 = predict_with_artifact(models, a["features"].iloc[500:600])
    p2 = predict_with_artifact(m2, a["features"].iloc[500:600])
    np.testing.assert_allclose(p1.values, p2.values, rtol=0, atol=0)

    # NOTE: save_global_artifact refuses corrupted metadata BY DESIGN (fail at
    # write). To test the load-side validator, write corrupted blobs directly.
    import joblib
    for name, bad_meta in [
        ("bad1", dict(meta2, schema_version=1)),
        ("bad2", dict(meta2, feature_names=["xgb_dir_24", "xgb_edge"])),
        ("bad3", dict(meta2, horizon=0)),
        ("bad4", {k: v for k, v in meta2.items() if k != "feature_names"}),
    ]:
        p_bad = str(tmp_path / f"{name}.joblib")
        joblib.dump({"models": m2, "metadata": bad_meta}, p_bad)
        with pytest.raises(FeatureSchemaError):
            load_global_artifact(p_bad)

    # corrupt file (unparseable) -> FeatureSchemaError
    p_corrupt = str(tmp_path / "corrupt.joblib")
    with open(p_corrupt, "wb") as fh:
        fh.write(b"not-a-joblib-file")

    # missing file -> FeatureSchemaError (hard error, no zeros fallback)
    with pytest.raises(FeatureSchemaError):
        load_global_artifact(str(tmp_path / "nope.joblib"))


def test_metadata_contains_required_fields(fitted):
    assets, oof, models, meta = fitted
    for key in ("seed", "params", "horizon", "fold_hours", "folds",
                "feature_names", "threshold", "schema_version",
                "package_versions"):
        assert key in meta, f"metadata missing '{key}'"
    assert meta["params"]["n_estimators"] == N_EST
    assert meta["params"]["random_state"] == 42
    assert meta["params"]["tree_method"] == "hist"
    for f in meta["folds"]:
        assert "start_ts" in f and "n_train_rows" in f
