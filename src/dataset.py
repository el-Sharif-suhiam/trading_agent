"""Two-stage dataset build — contract v2 section 4 (SCHEMA_VERSION = 2).

Stage A (training assets):
  load+sort+dedup raw CSV -> FeatureEngine.transform (92 causal cols) ->
  chronological 70/15/15 split -> ONE purged global walk-forward
  (fit_global_walkforward, pooled across ALL training assets) produces OOF
  xgb columns for train rows (NaN warm-up preserved) -> val+test rows are
  scored by the FROZEN final artifact -> 94-col frames (92 base +
  xgb_dir_24 + xgb_vol_24) -> StandardScaler fit ONLY on train rows
  >= xgb_valid_idx -> scaled CSVs + manifests (with xgb_valid_idx) +
  xgb_global.joblib + feature_schema.json (contract v2 section 2).

Stage B (unseen, --unseen-symbols):
  same base features -> SAME frozen artifact (load + validate) ->
  predict_with_artifact for ALL rows -> same frozen scaler -> unseen manifest.
  TEMPORAL VALIDITY: the artifact is causally valid ONLY for timestamps
  STRICTLY AFTER its metadata max_label_end_ts (the max label end over rows
  actually included in the final refit). Per unseen asset,
  xgb_valid_idx = first row index strictly after that cutoff (derived, NOT 0).
  Rows before it are excluded from evaluation (excluded_rows in the manifest).
  A missing cutoff (legacy artifact) = hard error — unseen evaluation is
  unavailable; never silently 0. Unseen data never touches any fitting step.

Manifest columns (every split): symbol, file, start_idx, end_idx,
  xgb_valid_idx, xgb_artifact_id, xgb_cutoff_ts, valid_start_ts,
  valid_end_ts, excluded_rows, valid_rows, feature_schema_version,
  built_utc. (built_utc is the only non-deterministic column; all other
  columns are byte-identical across rebuilds.)

Determinism: same raw + config seed -> identical manifest bytes (integers
and symbols only); the xgb artifact itself is seeded (tree_method=hist).

Escape hatch: env USE_XGB_FEATURES=0 builds a 92-column SCHEMA_VERSION=1-
style dataset WITHOUT any xgb columns or artifact (debugging only — NOT the
training diet; the neural model's input size changes, so checkpoints will
not match).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import FeatureEngine

SCHEMA_VERSION = 2
PORTFOLIO_STATE_COUNT = 5  # position, pnl, drawdown, timefrac, frame-flag
XGB_FEATURE_NAMES = ["xgb_dir_24", "xgb_vol_24"]

# contract v2 section 9 — types validated at read time (a wrong-typed config
# must fail the build loudly, not silently change a model's behaviour)
_XGB_KEYS = {
    "xgb_horizon": int,
    "xgb_n_estimators": int,
    "xgb_max_depth": int,
    "xgb_learning_rate": float,
    "xgb_n_jobs": int,
    "xgb_random_seed": int,
    "xgb_fold_hours": int,
    "xgb_min_history": int,
    "xgb_max_train_rows": int,
}


class AssetDataset:
    """Reader over a processed dir. Consumes BOTH schema v2 manifests
    (with an xgb_valid_idx column) and legacy ones (column absent -> 0)."""

    def __init__(self, processed_dir, split, window):
        self.processed_dir = processed_dir
        self.split = split
        self.window = window
        self.manifest = pd.read_csv(
            os.path.join(processed_dir, f"{split}_manifest.csv"))
        self.assets = []
        for _, r in self.manifest.iterrows():
            f = os.path.join(processed_dir, r.file)
            df = pd.read_csv(f, parse_dates=["datetime"])
            feats = df.drop(columns=["datetime", "close"],
                            errors="ignore").values.astype(np.float32)
            close = df.close.values.astype(np.float64)
            # first row index with valid xgb features (global row index in
            # the asset's processed CSV); legacy manifests -> 0
            xv = int(r.xgb_valid_idx) if "xgb_valid_idx" in self.manifest else 0
            self.assets.append({
                "symbol": r.symbol, "features": feats, "close": close,
                "start": int(r.start_idx), "end": int(r.end_idx),
                "xgb_valid_idx": xv,
            })
        self.feature_count = self.assets[0]["features"].shape[1]
        # ordered feature names (contract v2 §5: checkpoint metadata needs
        # them) — from the first processed CSV header
        head = pd.read_csv(os.path.join(processed_dir,
                                        self.manifest.file.iloc[0]), nrows=0)
        self.feature_names = [c for c in head.columns
                              if c not in ("datetime", "close")]
        assert len(self.feature_names) == self.feature_count

    def sample(self, rng, steps, window=0, crisis_bias=0.0):
        """Random episode start; `window` here is the FINE-window history
        requirement (160 for the v2 multi-frame observation). The weekly
        frame needs 1344 candles — the largest margin of all frames.
        Episodes never contain NaN-warmup xgb rows: the margin must clear
        BOTH the asset-start engine warm-up AND the xgb warm-up PLUS the
        full observation reach (weekly frame aggregates 1344 rows back from
        episode index i, so i-1343 must be >= xgb_valid_idx) — contract
        v2 section 4.2. lo = max(start + M, xgb_valid_idx + M), M =
        max(window, 1344)."""
        for _ in range(100):
            a = self.assets[int(rng.integers(len(self.assets)))]
            m = max(window, 1344)
            lo = max(a["start"] + m, a["xgb_valid_idx"] + m)
            hi = a["end"] - steps - 1
            if hi < lo:
                continue
            if crisis_bias > 0 and rng.random() < crisis_bias:
                s = self._crisis_start(rng, a, steps, max(window, 1344))
                if s is not None:
                    return a, s
            return a, int(rng.integers(lo, hi + 1))
        raise RuntimeError(
            f"No asset long enough for window={window} + steps={steps}; "
            "download more history or reduce window/rollout_steps")

    def _crisis_start(self, rng, a, steps, window):
        """Locate severe drawdown regions in this asset's close series and
        sample an episode start inside one. Returns None if no crisis found
        (e.g. mostly flat asset)."""
        if not hasattr(self, "_crisis_cache"):
            self._crisis_cache = {}
        key = (a["symbol"],)
        if key not in self._crisis_cache:
            c = a["close"]
            # rolling max drawdown over ~30 days (720h) on the split range only
            lookback = 720
            s = a["start"]; e = a["end"]
            idx = np.arange(s, e)
            if len(idx) < lookback + steps:
                self._crisis_cache[key] = None
                return None
            roll_max = np.maximum.accumulate(c[idx])
            dd = 1.0 - c[idx] / np.maximum(roll_max, 1e-12)
            # crisis = regions where drawdown exceeded 25% from running peak
            crisis_mask = dd > 0.25
            self._crisis_cache[key] = (idx, crisis_mask)
        cached = self._crisis_cache[key]
        if cached is None:
            return None
        idx, mask = cached
        candidates = idx[mask]
        # need a full obs REACH behind (weekly frame = window rows here —
        # sample() passes max(window,1344)), steps ahead, AND the obs reach
        # must clear the xgb warm-up NaN rows (contract v2 §4.2)
        valid = [i for i in candidates
                 if i - (window - 1) >= a["start"]
                 and i - (window - 1) >= a["xgb_valid_idx"]
                 and i + steps < a["end"]]
        if not valid:
            return None
        return int(valid[rng.integers(len(valid))])


# ---------------------------------------------------------------- helpers --

def _read_config(config_path):
    with open(config_path) as fh:
        cfg = json.load(fh)
    xcfg = {}
    for key, typ in _XGB_KEYS.items():
        if key in cfg and cfg[key] is not None:
            try:
                xcfg[key] = typ(cfg[key])
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"config key '{key}' has wrong type: expected {typ.__name__}, "
                    f"got {cfg[key]!r}") from e
    return cfg, xcfg


def _load_raw(path, min_rows=1000):
    raw = pd.read_csv(path, parse_dates=["datetime"])
    raw = (raw.sort_values("datetime")
              .drop_duplicates("datetime")
              .reset_index(drop=True))
    return raw


def _artifact_id(metadata):
    """Stable id of the xgb artifact = sha1 of its canonical metadata
    (created_utc excluded — it is bookkeeping, not content)."""
    m = {k: v for k, v in metadata.items() if k != "created_utc"}
    blob = json.dumps(m, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()


def _write_csv(processed_dir, name, raw, scaled, columns):
    out = pd.DataFrame(scaled.astype(np.float32), columns=columns)
    out.insert(0, "close", raw.close.values)
    out.insert(0, "datetime", raw.datetime.astype(str))
    out.to_csv(os.path.join(processed_dir, name), index=False)


def _write_schema(processed_dir, feature_names, market_count, xgb_meta,
                  assets, package_versions):
    schema = {
        "schema_version": SCHEMA_VERSION if xgb_meta else 1,
        "feature_names": list(feature_names),
        "market_feature_count": int(market_count),
        "portfolio_state_count": PORTFOLIO_STATE_COUNT,
        "state_dim": int(market_count + PORTFOLIO_STATE_COUNT),
        "scaler": {"n_features": int(market_count)},
        "assets": assets,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": package_versions,
    }
    if xgb_meta:
        schema["xgb"] = {
            "features": list(XGB_FEATURE_NAMES),
            "horizon": int(xgb_meta["horizon"]),
            "fold_hours": int(xgb_meta["fold_hours"]),
            "artifact": "xgb_global.joblib",
            "artifact_id": xgb_meta["artifact_id"],
        }
    path = os.path.join(processed_dir, "feature_schema.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(schema, fh, indent=2)
    os.replace(tmp, path)
    return schema


# ------------------------------------------------- temporal validity (B) --

def derive_unseen_valid_idx(datetimes, cutoff_ts, symbol="?"):
    """First row index whose datetime is STRICTLY AFTER the artifact's
    max_label_end_ts (contract v2 temporal section).

    Parameters
    ----------
    datetimes : Series/array of datetimes for ONE unseen asset (sorted
        ascending, as produced by _load_raw).
    cutoff_ts : artifact metadata max_label_end_ts (string/timestamp) — the
        maximum label_end_ts over rows ACTUALLY included in the final refit.
        None (legacy artifact) is a HARD ERROR: unseen evaluation is
        unavailable — never silently 0.
    symbol : for error messages only.

    Returns int (the derived xgb_valid_idx). Raises RuntimeError when no
    valid row exists (asset entirely at/before the cutoff) — do NOT relax
    the cutoff.
    """
    if cutoff_ts is None:
        raise RuntimeError(
            f"{symbol}: artifact lacks max_label_end_ts (legacy artifact, "
            "cross-asset temporal leakage risk): unseen evaluation is "
            "UNAVAILABLE — rebuild the dataset; never xgb_valid_idx=0")
    cutoff = pd.Timestamp(cutoff_ts)
    if pd.isna(cutoff):
        raise RuntimeError(
            f"{symbol}: artifact max_label_end_ts unparseable: {cutoff_ts!r}")
    ts = pd.to_datetime(pd.Series(datetimes), utc=True).reset_index(drop=True)
    if not ts.is_monotonic_increasing:
        raise RuntimeError(
            f"{symbol}: datetimes not sorted ascending — cannot derive a "
            "valid unseen boundary")
    # side='right': first index with ts > cutoff (strictly after)
    idx = int(ts.searchsorted(cutoff, side="right"))
    if idx >= len(ts):
        raise RuntimeError(
            f"{symbol}: no row strictly after the artifact cutoff "
            f"({cutoff_ts}) — the asset's entire history is at/before the "
            "final refit's label window. NOT relaxing the cutoff: download "
            "more history or mark the asset unseen-eligible later.")
    return idx


# ------------------------------------------------------------------ build --

def build(raw_dir, processed_dir, train_frac=.70, val_frac=.15,
          unseen_symbols=None, config_path="config/default.json"):
    os.makedirs(processed_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise RuntimeError("No raw CSV files found")
    cfg, xcfg = _read_config(config_path)
    use_xgb = os.environ.get("USE_XGB_FEATURES", "1") == "1" and \
        cfg.get("xgb_enabled", True)
    unseen_set = {x.replace("/", "_").upper() for x in (unseen_symbols or [])}

    engine = FeatureEngine()
    train_raw, unseen_raw = {}, {}
    for f in files:
        sym = os.path.basename(f).replace(".csv", "").upper()
        raw = _load_raw(f)
        if len(raw) < 1000:
            print("Skipping short asset", f)
            continue
        (unseen_raw if sym in unseen_set else train_raw)[sym] = (f, raw)
    if not train_raw:
        raise RuntimeError("No usable training assets")

    # ---- base features for every asset (92 causal cols, same math everywhere)
    train_feats = {s: engine.transform(raw)
                   for s, (f, raw) in train_raw.items()}
    unseen_feats = {s: engine.transform(raw)
                    for s, (f, raw) in unseen_raw.items()}

    xgb_meta = None
    final_models = None
    oof = {}
    xgb_valid_idx = {}
    if use_xgb:
        from .features.xgb_ensemble import (fit_global_walkforward,
                                            predict_with_artifact,
                                            save_global_artifact)

        # ---- Stage A: ONE pooled global walk-forward across ALL train assets
        assets = []
        for sym in sorted(train_feats):
            f, raw = train_raw[sym]
            n = len(raw)
            tr = int(n * train_frac)
            assets.append({"symbol": sym, "features": train_feats[sym],
                           "close": raw.close, "datetime": raw.datetime,
                           "train_end_idx": tr})
        oof, final_models, meta = fit_global_walkforward(assets, cfg=xcfg)
        xgb_meta = meta
        xgb_valid_idx = {k: int(v) for k, v in meta["xgb_valid_idx"].items()}

        # ---- frozen artifact: saved once, serves val/test/unseen/live
        art_path = os.path.join(processed_dir, "xgb_global.joblib")
        save_global_artifact(art_path, final_models, meta)
        print(f"saved global xgb artifact -> {art_path} "
              f"({meta['n_final_rows']} final rows, "
              f"{len(meta['folds'])} folds)")
    else:
        print("USE_XGB_FEATURES=0: building 92-col SCHEMA v1-style dataset "
              "WITHOUT xgb columns (debugging only — not the training diet)")

    # ---- manifest bookkeeping fields (contract v2 temporal section) -------
    # computed ONCE here so train/validation/test/unseen manifests agree
    built_utc = datetime.now(timezone.utc).isoformat()
    schema_version = 2 if xgb_meta else 1
    if xgb_meta is not None:
        artifact_id_str = _artifact_id(xgb_meta)   # excludes created_utc
        cutoff_ts_str = str(xgb_meta["max_label_end_ts"])
        # NOTE: xgb_meta["generation_id"] is the CONFIG fingerprint (params+
        # seed+horizon+fold_hours+max_train_rows+min_history) — a different,
        # intentionally-narrower identity than artifact_id (which hashes the
        # FULL metadata incl. data-derived bounds). No cross-equality here.
    else:
        artifact_id_str = ""     # diet build: no artifact exists
        cutoff_ts_str = ""       # no xgb cutoff — columns stay but empty

    def _ts_str(ts_all, i):
        """ISO string of timestamp at index i (bounds-checked)."""
        if i < 0 or i >= len(ts_all):
            raise RuntimeError(f"timestamp index {i} out of range "
                               f"(0, {len(ts_all)})")
        return str(ts_all.iloc[int(i)])

    # ---- assemble the 94-col (or 92-col diet) frame per training asset
    prepared = []
    scaler = StandardScaler()
    for sym in sorted(train_feats):
        f, raw = train_raw[sym]
        feat = train_feats[sym]
        n = len(raw)
        tr = int(n * train_frac)
        va = int(n * (train_frac + val_frac))
        if use_xgb:
            base = list(feat.columns)
            cols = oof[sym].iloc[:tr].reset_index(  # train rows only;
                drop=True)                          # NaN warm-up preserved
            # val+test rows scored by the FROZEN artifact (hard error on fail)
            tail = predict_with_artifact(final_models, feat.iloc[tr:])
            xgb_full = pd.concat([cols, tail], axis=0, ignore_index=True)
            feat = pd.concat([feat, xgb_full.reset_index(drop=True)], axis=1)
            if list(feat.columns) != base + XGB_FEATURE_NAMES:
                raise RuntimeError(
                    f"{sym}: assembled column order is wrong: "
                    f"{list(feat.columns)[-4:]}")
            # scaler fits ONLY on train rows with valid xgb features
            xv = xgb_valid_idx[sym]
            valid = np.flatnonzero(
                feat[XGB_FEATURE_NAMES].notna().all(axis=1).values[:tr])
            if not len(valid):
                raise RuntimeError(
                    f"{sym}: no train row has valid xgb features — "
                    "cannot fit scaler (data too short for fold warm-up?)")
            first_valid = int(valid[0])
            if xv >= 0 and first_valid != xv:
                # trust the walk-forward's own accounting, but cross-check
                print(f"[warn] {sym}: xgb_valid_idx {xv} != first finite row "
                      f"{first_valid}; using max")
            first_valid = max(first_valid, xv) if xv >= 0 else first_valid
            scaler.partial_fit(feat.values[first_valid:tr])
        else:
            first_valid = 0
            scaler.partial_fit(feat.values[:tr])
        prepared.append((sym, f, raw, feat, tr, va, first_valid))
    if not prepared:
        raise RuntimeError("No usable training assets")

    joblib.dump(scaler, os.path.join(processed_dir, "scaler.joblib"))

    # ---- scaled CSVs + manifests
    manifests = {"train": [], "validation": [], "test": [], "unseen_test": []}
    schema_assets = []

    def _scaled(feat):
        """Scale + DEFENSIVE NaN fill on the xgb columns: warm-up rows are
        marked invalid by xgb_valid_idx and excluded from obs by the
        sample() margins (contract §4.2) — the fill is a second safety net
        so a margin bug can never leak NaN into the model."""
        z = scaler.transform(feat.values)
        if use_xgb and np.isnan(z).any():
            # M4: narrow the fill to the xgb columns ONLY — a NaN in a BASE
            # feature column must stay visible (it would be a real bug), not
            # silently masked
            xgb_slice = slice(len(feat.columns) - len(XGB_FEATURE_NAMES),
                              len(feat.columns))
            mask = np.isnan(z[:, xgb_slice])
            if mask.any():
                z[:, xgb_slice] = np.where(mask, 0.0, z[:, xgb_slice])
        return z

    for sym, f, raw, feat, tr, va, xv in prepared:
        n = len(raw)
        name = sym.replace("/", "_") + "_features.csv"
        _write_csv(processed_dir, name, raw, _scaled(feat),
                   list(feat.columns))
        ts_all = pd.to_datetime(pd.Series(raw.datetime),
                                utc=True).reset_index(drop=True)
        for split, s, e in [("train", 0, tr), ("validation", tr, va),
                            ("test", va, n)]:
            # per-split temporal validity (contract v2 temporal section):
            # valid rows are [max(s, xv), e); valid_start/end are their
            # timestamps; excluded_rows counts rows inside the split that
            # xgb validity excludes (warm-up prefix — train split only)
            first_v = max(int(s), int(xv))
            excluded = first_v - int(s)
            manifests[split].append({
                "symbol": sym.replace("_", "/"), "file": name,
                "start_idx": int(s), "end_idx": int(e),
                "xgb_valid_idx": int(xv),
                "xgb_artifact_id": artifact_id_str,
                "xgb_cutoff_ts": cutoff_ts_str,
                "valid_start_ts": _ts_str(ts_all, first_v),
                "valid_end_ts": _ts_str(ts_all, e - 1),
                "excluded_rows": int(excluded),
                "valid_rows": int((e - s) - excluded),
                "feature_schema_version": int(schema_version),
                "built_utc": built_utc})
        schema_assets.append({
            "symbol": sym.replace("_", "/"),
            "splits": {"train": [0, int(tr)], "validation": [int(tr), int(va)],
                       "test": [int(va), int(n)]},
            "xgb_valid_idx": int(xv)})

    # ---- Stage B: unseen assets — SAME frozen artifact, SAME scaler --------
    # TEMPORAL VALIDITY (contract v2 temporal section): the final artifact's
    # predictions are causally valid ONLY for timestamps STRICTLY AFTER
    # max_label_end_ts (the max label end over rows ACTUALLY included in the
    # final refit). xgb_valid_idx = first row strictly after it — NEVER 0.
    # A missing cutoff (legacy artifact) = hard error here; fresh builds
    # always carry it because fit_global_walkforward computes it from the
    # actual fitting rows.
    if use_xgb:
        from .features.xgb_ensemble import predict_with_artifact
        cutoff_ts = meta.get("max_label_end_ts")
        if cutoff_ts is None:
            raise RuntimeError(
                "[Stage B] artifact metadata lacks max_label_end_ts — "
                "unseen evaluation is UNAVAILABLE (cross-asset temporal "
                "leakage risk). Rebuild the dataset; never xgb_valid_idx=0.")
        artifact_id = _artifact_id(meta)
        print(f"[Stage B] unseen validity starts strictly after "
              f"max_label_end_ts={cutoff_ts}")
    for sym in sorted(unseen_feats):
        f, raw = unseen_raw[sym]
        feat = unseen_feats[sym]
        n = len(raw)
        if use_xgb:
            xv = derive_unseen_valid_idx(raw.datetime, cutoff_ts, sym)
            sig = predict_with_artifact(final_models, feat)
            feat = pd.concat([feat, sig.reset_index(drop=True)], axis=1)
        else:
            xv = 0  # diet build has no xgb columns: everything valid
        ts_all = pd.to_datetime(pd.Series(raw.datetime),
                                utc=True).reset_index(drop=True)
        name = sym.replace("/", "_") + "_features.csv"
        _write_csv(processed_dir, name, raw, _scaled(feat),
                   list(feat.columns))
        manifests["unseen_test"].append({
            "symbol": sym.replace("_", "/"), "file": name, "start_idx": 0,
            "end_idx": int(n), "xgb_valid_idx": int(xv),
            "xgb_artifact_id": artifact_id_str,
            "xgb_cutoff_ts": cutoff_ts_str,
            "valid_start_ts": _ts_str(ts_all, int(xv)),
            "valid_end_ts": _ts_str(ts_all, n - 1),
            "excluded_rows": int(xv),          # rows 0..xv-1 are pre-cutoff
            "valid_rows": int(n - xv),
            "feature_schema_version": int(schema_version),
            "built_utc": built_utc})
        schema_assets.append({
            "symbol": sym.replace("_", "/"),
            "splits": {"unseen_test": [0, int(n)]},
            "xgb_valid_idx": int(xv)})

    for split, rows in manifests.items():
        path = os.path.join(processed_dir, f"{split}_manifest.csv")
        tmp = path + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, path)

    # ---- feature_schema.json (contract v2 section 2) + legacy meta.json
    from .features.xgb_ensemble import _pkg_versions
    pkgs = xgb_meta["package_versions"] if xgb_meta else _pkg_versions()
    if xgb_meta:
        xgb_meta = dict(xgb_meta)
        # same id the manifests carry (deterministic; excludes created_utc)
        xgb_meta["artifact_id"] = artifact_id_str
    _write_schema(processed_dir, list(prepared[0][3].columns),
                  prepared[0][3].shape[1], xgb_meta, schema_assets, pkgs)
    with open(os.path.join(processed_dir, "meta.json"), "w") as fh:
        json.dump({"feature_count": prepared[0][3].shape[1],
                   "assets": [p[0] for p in prepared]}, fh, indent=2,
                  default=str)
    print(f"Built {len(prepared)} training + {len(unseen_feats)} unseen "
          f"assets; features {prepared[0][3].shape[1]} "
          f"(+{PORTFOLIO_STATE_COUNT} state = {prepared[0][3].shape[1] + PORTFOLIO_STATE_COUNT} obs)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw-dir", default="data/raw")
    b.add_argument("--processed-dir", default="data/processed")
    b.add_argument("--unseen-symbols", nargs="*", default=[])
    b.add_argument("--config", default="config/default.json")
    a = p.parse_args()
    if a.cmd == "build":
        build(a.raw_dir, a.processed_dir, unseen_symbols=a.unseen_symbols,
              config_path=a.config)
