"""Agent A - causal unseen-boundary tests (contract v2 temporal section).

THE BUG THIS FILE LOCKS OUT: Stage B used to set unseen manifests'
xgb_valid_idx = 0, so unseen-asset rows from 2020 through the training
cutoff were scored by an artifact whose training data reached up to that
same cutoff - CROSS-ASSET TEMPORAL LEAKAGE for unseen evaluation.

Now: the artifact metadata carries max_label_end_ts (computed from the
ACTUAL final-refit rows), and xgb_valid_idx = first unseen row STRICTLY
after it. A legacy artifact without a cutoff fails LOUDLY - never 0.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.dataset import AssetDataset, _artifact_id, build, \
    derive_unseen_valid_idx
from src.features.xgb_ensemble import (
    FEATURE_NAMES, FeatureSchemaError, fit_global_walkforward,
    load_global_artifact, predict_with_artifact, save_global_artifact,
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
UNSEEN = ["DDD/USDT", "EEE/USDT"]  # EEE gets a SHORTER history
N = 6000  # rows per training asset


def _make_raw(n=N, seed=0, base=100.0, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq="h", tz="UTC")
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
    # DDD: same span as trainers; EEE: starts 3000h later (shorter history)
    _make_raw(seed=10, base=77.0).to_csv(raw_dir / "DDD_USDT.csv", index=False)
    _make_raw(seed=11, base=88.0, start="2020-01-01").iloc[3000:].to_csv(
        raw_dir / "EEE_USDT.csv", index=False)
    cfg_path = tmp_path_factory.mktemp("cfg") / "cfg.json"
    cfg_path.write_text(json.dumps(CFG))
    build(str(raw_dir), str(processed), unseen_symbols=UNSEEN,
          config_path=str(cfg_path))
    return processed, raw_dir, cfg_path


def _manifest(processed, split):
    return pd.read_csv(os.path.join(processed, f"{split}_manifest.csv"))


def _csv_ts(processed, fname):
    df = pd.read_csv(os.path.join(processed, fname), usecols=["datetime"])
    return pd.to_datetime(df.datetime, utc=True)


@pytest.fixture(scope="module")
def fitted():
    """Small direct walk-forward fit (assets like test_xgb_temporal)."""
    n = 3000
    assets = []
    for k, sym in enumerate(["A/USDT", "B/USDT", "C/USDT"]):
        rng = np.random.default_rng(k + 1)
        t = np.arange(n)
        ret = 0.0015 * np.sin(2 * np.pi * t / 500.0) + rng.normal(0, 0.004, n)
        close = pd.Series(100.0 * np.exp(np.cumsum(ret)))
        ts = pd.Series(pd.date_range("2024-01-01", periods=n, freq="h",
                                     tz="UTC"))
        feats = pd.DataFrame({
            "f_ret": np.r_[0.0, ret[1:]],
            "f_ma5": close.rolling(5).mean().bfill(),
            "f_ma20": close.rolling(20).mean().bfill(),
            "f_std5": close.rolling(5).std(ddof=1).bfill(),
            "f_rsi": (t % 50) / 50.0, "f_rank": (t % 97) / 97.0,
        })
        assets.append({"symbol": sym, "features": feats, "close": close,
                       "datetime": ts, "train_end_idx": n})
    oof, models, meta = fit_global_walkforward(assets, dict(CFG))
    return assets, oof, models, meta


# ---------------------------------------------------------------- (1)+(2) --
def test_unseen_boundary_first_row_strictly_after_cutoff(built):
    """OLD BEHAVIOUR (xgb_valid_idx=0) FAILS THIS: row[-1] (data far after
    the cutoff) would have to be <= max_label_end_ts, which is false."""
    processed, _, _ = built
    _, meta = load_global_artifact(
        os.path.join(processed, "xgb_global.joblib"), require_cutoff=False)
    cutoff = pd.Timestamp(meta["max_label_end_ts"])
    u = _manifest(processed, "unseen_test")
    for _, r in u.iterrows():
        ts = _csv_ts(processed, r.file)
        xv = int(r.xgb_valid_idx)
        assert xv > 0, "derived boundary must NOT be 0 (old bug)"
        # row xv-1 is at/before the cutoff; row xv strictly after
        assert ts.iloc[xv - 1] <= cutoff, (
            f"{r.symbol}: row xv-1 ts {ts.iloc[xv-1]} must be <= cutoff "
            f"{cutoff}")
        assert ts.iloc[xv] > cutoff, (
            f"{r.symbol}: row xv ts {ts.iloc[xv]} must be strictly after "
            f"cutoff {cutoff}")
        # ALL post-cutoff rows enter: every row >= xv strictly after cutoff
        assert (ts.iloc[xv:] > cutoff).all()
        assert (ts.iloc[:xv] <= cutoff).all()


def test_unseen_sample_never_enters_pre_cutoff_region(built):
    """sample() margins clear the derived unseen boundary too."""
    processed, _, _ = built
    ds = AssetDataset(str(processed), "unseen_test", window=160)
    rng = np.random.default_rng(0)
    for _ in range(60):
        a, s = ds.sample(rng, steps=100, window=160)
        # the RETURNED asset governs the margin (not the loop's asset)
        assert s >= a["xgb_valid_idx"] + max(160, 1344), \
            (a["symbol"], s, a["xgb_valid_idx"])
        assert s + 100 < a["end"]


# ------------------------------------------------------------------- (3) --
def test_legacy_artifact_missing_cutoff_fails_loudly(tmp_path, fitted):
    """A legacy artifact (no max_label_end_ts): default load REJECTS; the
    explicit require_cutoff=False path returns cutoff=None and any unseen
    derivation from it raises - NEVER xgb_valid_idx=0."""
    import joblib
    assets, oof, models, meta = fitted
    legacy_meta = {k: v for k, v in meta.items()
                   if k not in ("max_label_end_ts", "train_cutoff_ts",
                                "train_start_ts", "generation_id",
                                "training_config_fingerprint",
                                "training_assets", "target_definitions",
                                "purge_rule")}
    p = str(tmp_path / "legacy.joblib")
    joblib.dump({"models": models, "metadata": legacy_meta}, p)

    # default: loud rejection
    with pytest.raises(FeatureSchemaError, match="max_label_end_ts"):
        load_global_artifact(p)

    # explicit compat path: loads, but cutoff is None (never fabricated)
    _, m2 = load_global_artifact(p, require_cutoff=False)
    assert m2["max_label_end_ts"] is None

    # unseen derivation from a None cutoff = hard error
    ts = pd.date_range("2024-01-01", periods=5000, freq="h", tz="UTC")
    with pytest.raises(RuntimeError, match="max_label_end_ts"):
        derive_unseen_valid_idx(ts, m2["max_label_end_ts"], "ZZZ/USDT")

    # and a NaT/unparseable cutoff is equally hard-rejected
    bad_meta = dict(meta); bad_meta["max_label_end_ts"] = "not-a-date"
    p_bad = str(tmp_path / "badts.joblib")
    joblib.dump({"models": models, "metadata": bad_meta}, p_bad)
    with pytest.raises(FeatureSchemaError):
        load_global_artifact(p_bad)


def test_new_artifact_default_load_requires_and_carries_cutoff(fitted):
    assets, oof, models, meta = fitted
    assert isinstance(meta["max_label_end_ts"], str)
    pd.Timestamp(meta["max_label_end_ts"])  # parses
    for key in ("train_start_ts", "train_cutoff_ts", "training_assets",
                "target_definitions", "purge_rule",
                "training_config_fingerprint", "generation_id"):
        assert key in meta, f"metadata missing temporal field '{key}'"
    assert meta["generation_id"] == meta["training_config_fingerprint"]
    # generation_id = config fingerprint; artifact_id = full metadata sha1
    # (different by design — generation_id is stable across data-boundary
    # changes that don't alter the training config)
    blob = json.dumps(
        {"params": meta["params"], "seed": meta["seed"],
         "horizon": meta["horizon"], "fold_hours": meta["fold_hours"],
         "max_train_rows": meta["max_train_rows"],
         "min_history": meta["min_history"]},
        sort_keys=True, default=str).encode()
    assert meta["training_config_fingerprint"] == \
        hashlib.sha1(blob).hexdigest()
    assert meta["generation_id"] == meta["training_config_fingerprint"]


# ------------------------------------------------------------------- (4) --
def test_artifact_with_incompatible_feature_metadata_rejected(
        tmp_path, fitted):
    import joblib
    assets, oof, models, meta = fitted
    # wrong output feature names
    bad = dict(meta, feature_names=["xgb_dir_24", "xgb_edge"])
    p = str(tmp_path / "badnames.joblib")
    save_error = None
    try:
        save_global_artifact(p, models, bad)  # refuses at WRITE time
    except FeatureSchemaError as e:
        save_error = e
    assert save_error is not None, "save must refuse incompatible metadata"
    joblib.dump({"models": models, "metadata": bad}, p)  # bypass save guard
    with pytest.raises(FeatureSchemaError):
        load_global_artifact(p)
    # wrong INPUT feature names -> predict_with_artifact rejects at use time
    a = assets[0]
    with pytest.raises(FeatureSchemaError):
        predict_with_artifact(
            models, a["features"].rename(columns={"f_ret": "f_ret_x"}))


# ------------------------------------------------------------------- (5) --
def test_changed_cutoff_changes_boundary():
    """Synthetic metadata: moving max_label_end_ts moves the boundary."""
    n = 500
    ts = pd.Series(pd.date_range("2024-01-01", periods=n, freq="h",
                                 tz="UTC"))
    i1 = derive_unseen_valid_idx(ts, ts.iloc[100], "S/USDT")
    i2 = derive_unseen_valid_idx(ts, ts.iloc[300], "S/USDT")
    assert i1 == 101 and i2 == 301  # first STRICTLY after
    assert i1 < i2
    # cutoff exactly ON a row's ts: that row is excluded (strictness)
    i3 = derive_unseen_valid_idx(ts, ts.iloc[100] + pd.to_timedelta(30,
                                                                   unit="min"))
    assert i3 == 101
    # cutoff at the last row -> nothing valid after -> loud error, no relax
    with pytest.raises(RuntimeError):
        derive_unseen_valid_idx(ts, ts.iloc[n - 1], "S/USDT")
    with pytest.raises(RuntimeError):
        derive_unseen_valid_idx(ts, ts.iloc[-1] + pd.to_timedelta(5, unit="h"),
                                "S/USDT")


# ------------------------------------------------------------------- (6) --
def test_final_metadata_max_label_end_recomputed_exactly(fitted):
    """max_label_end_ts in metadata must equal an INDEPENDENT recomputation
    over the eligible rows, and stay strictly before train_cutoff_ts
    (forward-label information never reaches historical scoring)."""
    assets, oof, models, meta = fitted
    H = meta["horizon"]
    cutoff = pd.Timestamp(meta["train_cutoff_ts"])
    recomputed = None
    for a in assets:
        ts = pd.to_datetime(a["datetime"], utc=True).reset_index(drop=True)
        lab_end = ts.shift(-H)
        t_idx = pd.RangeIndex(len(ts))
        elig = lab_end.notna() & (t_idx < a["train_end_idx"]) & \
            (lab_end < cutoff)
        m = lab_end[elig].max()
        recomputed = m if recomputed is None else max(recomputed, m)
    assert pd.Timestamp(meta["max_label_end_ts"]) == recomputed
    assert pd.Timestamp(meta["max_label_end_ts"]) < cutoff, (
        "final refit max label end must be STRICTLY before the train cutoff")
    # never earlier than the last fold's own purge bound
    fmax = max(pd.Timestamp(f["max_label_end_ts"]) for f in meta["folds"]
               if "max_label_end_ts" in f)
    assert pd.Timestamp(meta["max_label_end_ts"]) >= fmax


# ------------------------------------------------------------------- (7) --
def test_manifests_record_cutoff_and_excluded_rows_accurately(built):
    processed, _, _ = built
    models, meta = load_global_artifact(
        os.path.join(processed, "xgb_global.joblib"), require_cutoff=False)
    cutoff = pd.Timestamp(meta["max_label_end_ts"])
    expected_id = _artifact_id(meta)
    for split in ("train", "validation", "test", "unseen_test"):
        m = _manifest(processed, split)
        for col in ("xgb_artifact_id", "xgb_cutoff_ts", "valid_start_ts",
                    "valid_end_ts", "excluded_rows", "valid_rows",
                    "feature_schema_version", "built_utc"):
            assert col in m.columns, f"{split} manifest missing '{col}'"
        assert (m.xgb_artifact_id == expected_id).all()
        # compare as timestamps (isoformat 'T' vs pandas ' ' formatting)
        assert m.xgb_cutoff_ts.map(
            lambda s: pd.Timestamp(s) == cutoff).all()
        assert (m.feature_schema_version == 2).all()
        # built_utc parses and excluded+valid == split size
        for _, r in m.iterrows():
            pd.Timestamp(r.built_utc)
            assert int(r.excluded_rows) + int(r.valid_rows) == \
                int(r.end_idx) - int(r.start_idx)
    # unseen: excluded == xgb_valid_idx, valid_start_ts == ts[xgb_valid_idx]
    for _, r in _manifest(processed, "unseen_test").iterrows():
        ts = _csv_ts(processed, r.file)
        xv = int(r.xgb_valid_idx)
        assert int(r.excluded_rows) == xv
        assert int(r.valid_rows) == int(r.end_idx) - xv
        assert pd.Timestamp(r.valid_start_ts) == ts.iloc[xv]
        assert pd.Timestamp(r.valid_end_ts) == ts.iloc[int(r.end_idx) - 1]
    # train: warm-up prefix excluded, exactly the pre-cutoff rows
    for _, r in _manifest(processed, "train").iterrows():
        ts = _csv_ts(processed, r.file)
        xv = int(r.xgb_valid_idx)
        assert int(r.excluded_rows) == xv
        assert pd.Timestamp(r.valid_start_ts) == ts.iloc[xv]
        # every excluded row is at/before the cutoff (train warm-up rows)
        assert (ts.iloc[:xv] <= cutoff).all()


# ------------------------------------------------------------------- (8) --
def test_walkforward_behaviour_intact(fitted):
    """Existing walk-forward invariants still hold (full set lives in
    tests/test_xgb_temporal.py - run alongside)."""
    assets, oof, models, meta = fitted
    assert len(meta["folds"]) >= 2
    for sym, df in oof.items():
        fv = df[FEATURE_NAMES[0]].first_valid_index()
        assert fv is not None and fv == meta["xgb_valid_idx"][sym]
        assert df.iloc[:fv].isna().all().all()
        v = df.dropna()
        assert v[FEATURE_NAMES[0]].between(0, 1).all()
        assert v[FEATURE_NAMES[1]].between(0, 1).all()
    # determinism key present and stable
    fp = meta["training_config_fingerprint"]
    _, _, meta2 = fit_global_walkforward(assets, dict(CFG))
    assert meta2["training_config_fingerprint"] == fp
    # folds untouched by the new fields
    for f in meta["folds"]:
        assert "start_ts" in f and "n_train_rows" in f


# ------------------------------------------------------------------- (9) --
def test_training_vs_unseen_separation_intact(built):
    processed, _, _ = built
    _, meta = load_global_artifact(
        os.path.join(processed, "xgb_global.joblib"), require_cutoff=False)
    # artifact trained ONLY on training assets (symbols recorded as given to
    # the fitter — underscore form from raw filenames; normalize both sides)
    got = {s.replace("_", "/") for s in meta["training_assets"]}
    assert got == set(SYMS)
    assert not (set(UNSEEN) & got)
    train_syms = set(_manifest(processed, "train").symbol)
    unseen_syms = set(_manifest(processed, "unseen_test").symbol)
    assert not (train_syms & unseen_syms)
    assert unseen_syms == set(UNSEEN)
    # unseen boundary derived FROM the artifact cutoff, not fitted data
    for _, r in _manifest(processed, "unseen_test").iterrows():
        ts = _csv_ts(processed, r.file)
        xv_expect = derive_unseen_valid_idx(
            ts, meta["max_label_end_ts"], r.symbol)
        assert int(r.xgb_valid_idx) == xv_expect


# ------------------------------------------------------------------ (10) --
def test_scaler_path_unchanged_no_leakage(built, tmp_path):
    """Scaler fit ONLY on train rows >= xgb_valid_idx: instrument
    StandardScaler.partial_fit during a fresh build and assert every fit
    chunk (a) covers exactly [xgb_valid_idx, train_end) per asset — warm-up
    rows are NOT in the fit — and (b) contains no NaN (no imputation leaked
    into the scaler). The scaler code path itself is unchanged."""
    from sklearn.preprocessing import StandardScaler
    processed, raw_dir, cfg_path = built
    chunks = []
    orig_pf = StandardScaler.partial_fit

    def spy_pf(self, X, *a, **kw):
        chunks.append(np.asarray(X, dtype=np.float64))
        return orig_pf(self, X, *a, **kw)

    processed2 = tmp_path / "processed_spy"
    orig_pf_patched = StandardScaler.partial_fit
    StandardScaler.partial_fit = spy_pf
    try:
        build(str(raw_dir), str(processed2), unseen_symbols=UNSEEN,
              config_path=str(cfg_path))
    finally:
        StandardScaler.partial_fit = orig_pf_patched

    tr_m = _manifest(processed2, "train")
    assert len(chunks) == len(tr_m), \
        "scaler.partial_fit must be called once per training asset"
    # build order == sorted symbols; per-asset fit rows = train_end - xv
    rows_by_sym = {r.symbol: (int(r.end_idx) - int(r.xgb_valid_idx),
                              int(r.xgb_valid_idx)) for _, r in tr_m.iterrows()}
    expected_sizes = [rows_by_sym[s][0] for s in sorted(rows_by_sym)]
    for chunk, size in zip(chunks, expected_sizes):
        assert chunk.shape[0] == size, (
            f"scaler fit chunk has {chunk.shape[0]} rows, expected {size} "
            "(= train_end - xgb_valid_idx): warm-up rows must be excluded "
            "from the scaler fit (normalization leakage)")
        assert np.isfinite(chunk).all(), \
            "scaler input must be finite — no NaN imputation may leak into it"
    # sizes strictly smaller than the full train split (warm-up excluded)
    for sym in sorted(rows_by_sym):
        size, xv = rows_by_sym[sym]
        if xv > 0:
            assert size < int(N * .70)


# ------------------------------------------------- real data/processed_v2 --
def test_real_processed_v2_legacy_artifact_rejected_for_unseen():
    """REAL-DATA check on the shipped artifact (post-rebuild): it now
    CARRIES the temporal metadata — default load succeeds and the unseen
    boundary derives from its actual max_label_end_ts. Kept as a real-data
    regression either way: if the artifact regresses to a legacy one
    (missing max_label_end_ts), the strict path must fail loudly and the
    derivation must refuse. Skipped when the artifact is absent."""
    art = os.path.join("data", "processed_v2", "xgb_global.joblib")
    if not os.path.exists(art):
        pytest.skip("data/processed_v2/xgb_global.joblib not present")
    _, meta = load_global_artifact(art)  # default: strict
    cut = meta.get("max_label_end_ts")
    if cut is None:
        # legacy artifact reappeared: strict default rejects loudly, the
        # explicit compat path returns None, and the derivation refuses
        with pytest.raises(FeatureSchemaError, match="max_label_end_ts"):
            load_global_artifact(art)
        _, legacy = load_global_artifact(art, require_cutoff=False)
        assert legacy["max_label_end_ts"] is None
        ts = pd.date_range("2024-10-13", periods=100, freq="h", tz="UTC")
        with pytest.raises(RuntimeError):
            derive_unseen_valid_idx(ts, None, "ADA/USDT")
        return
    # cutoff-bearing artifact: manifest boundary must match the metadata
    man = pd.read_csv(os.path.join("data", "processed_v2",
                                   "unseen_test_manifest.csv"))
    cut_ts = pd.Timestamp(cut)
    for _, row in man.iterrows():
        xv = int(row["xgb_valid_idx"])
        df = pd.read_csv(os.path.join("data", "processed_v2", row["file"]),
                         parse_dates=["datetime"], nrows=xv + 2)
        assert df.datetime.iloc[xv - 1] <= cut_ts, row["symbol"]
        assert df.datetime.iloc[xv] > cut_ts, row["symbol"]
