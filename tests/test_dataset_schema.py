"""Agent B — dataset two-stage build tests (contract v2 sections 2/3/4).

Synthetic raw dir (3 training assets + 1 unseen) -> full build -> verify
manifest splits, xgb warm-up accounting, scaler/schema consistency,
AssetDataset xgb_valid_idx respect, rebuild determinism (manifest bytes),
and artifact roundtrip. Small xgb sizes (n_estimators=40, fold_hours=240)
keep the whole module under ~3 minutes.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.dataset import AssetDataset, build
from src.features.xgb_ensemble import (
    FeatureSchemaError,
    load_global_artifact,
)

CFG = {
    "xgb_enabled": True,
    "xgb_horizon": 24,
    "xgb_n_estimators": 40,
    "xgb_max_depth": 4,
    "xgb_learning_rate": 0.05,
    "xgb_n_jobs": 2,
    "xgb_random_seed": 42,
    "xgb_fold_hours": 240,
    "xgb_min_history": 800,
    "xgb_max_train_rows": 5000,
}

SYMS = ["AAA/USDT", "BBB/USDT", "CCC/USDT"]
UNSEEN = ["DDD/USDT"]
N = 6000  # rows per asset


def _make_raw(n=N, seed=0, base=100.0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    c = base * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    return pd.DataFrame({
        "datetime": t, "open": c * .99, "high": c * 1.01, "low": c * .98,
        "close": c, "volume": np.abs(rng.normal(1, .3, n)) + .1})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One full build shared by the module (the expensive part)."""
    raw_dir = tmp_path_factory.mktemp("raw")
    processed = tmp_path_factory.mktemp("processed") / "processed"
    for i, sym in enumerate(SYMS):
        _make_raw(seed=i, base=50.0 + 40 * i).to_csv(
            raw_dir / (sym.replace("/", "_") + ".csv"), index=False)
    for i, sym in enumerate(UNSEEN):
        _make_raw(seed=10 + i, base=77.0).to_csv(
            raw_dir / (sym.replace("/", "_") + ".csv"), index=False)
    cfg_path = tmp_path_factory.mktemp("cfg") / "cfg.json"
    cfg_path.write_text(json.dumps(CFG))
    build(str(raw_dir), str(processed), unseen_symbols=UNSEEN,
          config_path=str(cfg_path))
    return processed, raw_dir, cfg_path


def _manifest(processed, split):
    return pd.read_csv(os.path.join(processed, f"{split}_manifest.csv"))


def test_manifest_splits_correct(built):
    processed, _, _ = built
    tr = int(N * .70)
    va = int(N * .85)
    for sym in SYMS:
        rows = _manifest(processed, "train")
        r = rows[rows.symbol == sym].iloc[0]
        assert (r.start_idx, r.end_idx) == (0, tr)
        assert "xgb_valid_idx" in rows.columns
        rows_v = _manifest(processed, "validation")
        rv = rows_v[rows_v.symbol == sym].iloc[0]
        assert (rv.start_idx, rv.end_idx) == (tr, va)
        rows_t = _manifest(processed, "test")
        rt = rows_t[rows_t.symbol == sym].iloc[0]
        assert (rt.start_idx, rt.end_idx) == (va, N)
    # unseen stage B
    u = _manifest(processed, "unseen_test")
    assert sorted(u.symbol.tolist()) == sorted(UNSEEN)
    assert (u.end_idx == N).all()
    # temporal validity (contract v2 temporal section): xgb_valid_idx is the
    # first row STRICTLY AFTER the artifact cutoff — NOT 0 (old leaky bug)
    _, meta = load_global_artifact(
        os.path.join(processed, "xgb_global.joblib"), require_cutoff=False)
    cutoff = pd.Timestamp(meta["max_label_end_ts"])
    for _, r in u.iterrows():
        assert int(r.xgb_valid_idx) > 0
        assert int(r.excluded_rows) == int(r.xgb_valid_idx)
        df = pd.read_csv(os.path.join(processed, r.file),
                         usecols=["datetime"])
        ts = pd.to_datetime(df.datetime, utc=True)
        assert ts.iloc[int(r.xgb_valid_idx) - 1] <= cutoff
        assert ts.iloc[int(r.xgb_valid_idx)] > cutoff


def test_xgb_valid_idx_consistent_with_nan_warmup(built):
    processed, _, _ = built
    rows = _manifest(processed, "train")
    for _, r in rows.iterrows():
        df = pd.read_csv(os.path.join(processed, r.file))
        xv = int(r.xgb_valid_idx)
        assert 0 < xv < N, f"{r.symbol}: warm-up must be a real prefix"
        # Warm-up rows: xgb columns carry the documented 'invalid' signature
        # 0.0 (defensive NaN fill AFTER scaling — dataset build 'second
        # safety net'); validity is governed by xgb_valid_idx + sample()
        # margins, never by the fill value. From xv on: finite.
        wu = df.loc[:xv - 1, ["xgb_dir_24", "xgb_vol_24"]]
        assert np.isfinite(wu.values).all() and (wu.values == 0).all(), \
            "warm-up xgb cells must be the exact 0.0 invalid signature"
        assert df.loc[xv:, ["xgb_dir_24", "xgb_vol_24"]].notna().all().all()
        assert set(df.columns) - {"datetime", "close"} == \
            set(_market_names()) - set()


_MARKET_NAMES = None


def _market_names():
    global _MARKET_NAMES
    if _MARKET_NAMES is None:
        from src.features.engine import FeatureEngine
        fe = FeatureEngine()
        feats = fe.transform(_make_raw(200, 0))
        _MARKET_NAMES = list(feats.columns) + ["xgb_dir_24", "xgb_vol_24"]
    return _MARKET_NAMES


def test_scaler_and_schema_consistent(built):
    processed, _, _ = built
    schema = json.load(open(os.path.join(processed, "feature_schema.json")))
    assert schema["schema_version"] == 2
    assert len(schema["feature_names"]) == 94
    assert schema["feature_names"] == _market_names()  # exact order
    assert schema["market_feature_count"] == 94
    assert schema["portfolio_state_count"] == 5
    assert schema["state_dim"] == 99
    assert schema["xgb"]["features"] == ["xgb_dir_24", "xgb_vol_24"]
    assert schema["xgb"]["horizon"] == 24
    assert schema["xgb"]["artifact"] == "xgb_global.joblib"
    assert schema["scaler"]["n_features"] == 94
    assert schema["package_versions"]["xgboost"]
    assert os.path.exists(os.path.join(processed, "xgb_global.joblib"))
    # schema asset entries agree with manifests
    by_sym = {a["symbol"]: a for a in schema["assets"]}
    for sym in SYMS:
        assert by_sym[sym]["xgb_valid_idx"] == \
            int(_manifest(processed, "train")
                .query("symbol == @sym").xgb_valid_idx.iloc[0])
    # feature CSV column order == schema order
    df = pd.read_csv(os.path.join(processed,
                                  SYMS[0].replace("/", "_") + "_features.csv"),
                     nrows=2)
    assert [c for c in df.columns if c not in ("datetime", "close")] == \
        schema["feature_names"]


def test_dataset_respects_xgb_valid_idx(built):
    processed, _, _ = built
    ds = AssetDataset(str(processed), "train", window=160)
    assert ds.feature_count == 94
    for a in ds.assets:
        assert a["xgb_valid_idx"] > 0
        rng = np.random.default_rng(0)
        for _ in range(30):
            _, s = ds.sample(rng, steps=100, window=160)
            assert s >= max(1344, a["xgb_valid_idx"]), \
                "sample() must never start on a NaN-warmup xgb row"


def test_rebuild_deterministic_manifest_bytes(built, tmp_path):
    processed, raw_dir, cfg_path = built
    processed2 = tmp_path / "processed2"
    build(str(raw_dir), str(processed2), unseen_symbols=UNSEEN,
          config_path=str(cfg_path))
    for split in ("train", "validation", "test", "unseen_test"):
        a = pd.read_csv(processed / f"{split}_manifest.csv")
        b = pd.read_csv(processed2 / f"{split}_manifest.csv")
        # built_utc is wall-clock bookkeeping (like schema created_utc);
        # every CONTENT column must be byte-identical across rebuilds
        a = a.drop(columns=["built_utc"])
        b = b.drop(columns=["built_utc"])
        assert a.equals(b), f"{split}_manifest.csv content differs across " \
            "rebuilds (excluding built_utc)"


def test_artifact_roundtrip_loads_and_validates(built, tmp_path):
    processed, _, _ = built
    models, meta = load_global_artifact(
        os.path.join(processed, "xgb_global.joblib"))
    assert meta["schema_version"] == 2 and meta["horizon"] == 24
    assert set(models["feature_names"]) == {"xgb_dir_24", "xgb_vol_24"}
    # tampered metadata rejected
    bad = dict(meta); bad["schema_version"] = 99
    from src.features.xgb_ensemble import save_global_artifact
    p_bad = str(tmp_path / "bad.joblib")
    with pytest.raises(FeatureSchemaError):
        save_global_artifact(p_bad, models, bad)
    with pytest.raises(FeatureSchemaError):
        load_global_artifact(str(tmp_path / "missing.joblib"))


def test_use_xgb_env_zero_builds_diet(built, tmp_path, monkeypatch):
    processed, raw_dir, cfg_path = built
    monkeypatch.setenv("USE_XGB_FEATURES", "0")
    processed2 = tmp_path / "processed_diet"
    build(str(raw_dir), str(processed2), unseen_symbols=UNSEEN,
          config_path=str(cfg_path))
    schema = json.load(open(os.path.join(processed2, "feature_schema.json")))
    assert schema["schema_version"] == 1
    assert schema["market_feature_count"] == 92
    assert schema["state_dim"] == 97
    assert "xgb" not in schema
    assert not os.path.exists(os.path.join(processed2, "xgb_global.joblib"))
