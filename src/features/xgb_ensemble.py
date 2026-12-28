"""Global XGBoost signal features - purged walk-forward out-of-fold (OOF).

Contract v2 section 1/3. Replaces the old per-asset in-sample `fit_ensemble`
design, which was leaky by construction (one model fit on ALL train rows,
then used to score those same rows).

New design (ONE global ensemble pooled across ALL training assets):

Targets (horizon H = xgb_horizon, default 24 hourly bars):
  y_dir(t)   = 1 if close[t+H] > close[t] else 0     (NaN for last H rows)
  fwd_vol(t) = std of hourly log-returns t+1..t+H    (NaN for last H rows)
               (pandas rolling std, ddof=1 -- sample std)
  high-vol label = fwd_vol(t) > threshold, where threshold = MEDIAN of the
               fold-eligible fwd_vol values ONLY (per fold; for the final
               refit, median of all eligible train targets). Never global,
               never computed from rows whose labels reach into the fold.

Purged walk-forward (contract section 3):
  Folds live on GLOBAL wall-clock time. Fold F covers
  [F_start, F_start + fold_hours). Its training rows are pooled samples from
  ALL assets where the label FULLY MATURED STRICTLY BEFORE the fold start:
      label_end_ts(t) = ts(t + H)  <  F_start        (strict inequality)
  so no training label ever peeks into the fold it scores. Folds start once
  >= xgb_min_history eligible pooled samples exist, run to the minimum
  train_end over assets, stepping fold_hours. Training rows are capped at
  xgb_max_train_rows keeping the MOST RECENT ones.

Final artifact: both models refit on ALL eligible train rows
(label_end_ts < min over assets of train_end_ts); vol threshold from those
same eligible targets. This one artifact serves validation/test/unseen/live.

Determinism: fixed seed + tree_method "hist" (deterministic histogram by
default) + fixed n_jobs. Two identical calls agree to ~1e-7; the test allows
1e-6 for thread-level floating-point nondeterminism.

Missing-class safety: if a FOLD's y_dir has a single class, the fold is
SKIPPED (its OOF rows stay NaN and are tracked as invalid in fold metadata).
The FINAL refit raises ValueError on a single class: with 17 pooled assets
this is pathological, and a constant-probability artifact would silently
degrade every downstream consumer (hard-fail is safer than a fallback).

Sacred rules intact: these two columns are INPUT EYES only (rule #4) -- the
neural agent decides how to use them; no trading rule is ever forced.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HORIZON_DEFAULT = 24
SCHEMA_VERSION = 2
FEATURE_NAMES = ["xgb_dir_24", "xgb_vol_24"]

# cfg keys -> defaults (contract section 9; config/default.json may override)
_CFG_DEFAULTS = {
    "xgb_horizon": 24,
    "xgb_n_estimators": 300,
    "xgb_max_depth": 4,
    "xgb_learning_rate": 0.05,
    "xgb_n_jobs": 4,
    "xgb_random_seed": 42,
    "xgb_fold_hours": 720,
    "xgb_min_history": 2000,
    "xgb_max_train_rows": 150000,
}


class FeatureSchemaError(Exception):
    """Raised when an xgb artifact's metadata is missing/mismatched."""


def _cfg(cfg):
    merged = dict(_CFG_DEFAULTS)
    if cfg:
        for k, v in cfg.items():
            if k in merged and v is not None:
                merged[k] = v
    return merged


def make_targets(close: pd.Series, horizon: int = HORIZON_DEFAULT):
    """Exact target definitions (contract section 1).

    Returns (y_dir, fwd_vol) as float64 Series indexed like `close`.
      y_dir(t)  = 1.0 if close[t+horizon] > close[t] else 0.0
      fwd_vol(t)= std (ddof=1) of log(close[i]/close[i-1]) for i in t+1..t+horizon
    The LAST `horizon` rows of BOTH are NaN (label window leaves the data).
    """
    close = pd.Series(close, dtype="float64").reset_index(drop=True)
    fut = close.shift(-horizon)
    y_dir = (fut > close).astype("float64")
    y_dir[fut.isna()] = np.nan

    logret = np.log(close / close.shift(1))
    # rolling(24).std() at i = std(logret[i-23..i]); shift(-horizon) at t
    # gives std(logret[t+1..t+horizon]) -- exactly indices t+1..t+horizon.
    fwd_vol = logret.rolling(horizon, min_periods=horizon).std(ddof=1).shift(-horizon)
    return y_dir, fwd_vol


def _xgb_params(cfg):
    import xgboost as xgb  # noqa: F401  (import check: hard error if absent)

    return dict(
        n_estimators=int(cfg["xgb_n_estimators"]),
        max_depth=int(cfg["xgb_max_depth"]),
        learning_rate=float(cfg["xgb_learning_rate"]),
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",          # deterministic histogram (CPU only)
        n_jobs=int(cfg["xgb_n_jobs"]),
        random_state=int(cfg["xgb_random_seed"]),
        eval_metric="logloss",
        verbosity=0,
    )


def _fit_one(params, X, y):
    import xgboost as xgb

    model = xgb.XGBClassifier(**params)
    model.fit(np.ascontiguousarray(X, dtype="float32"), np.asarray(y, dtype="int64"))
    return model


def _proba(model, X):
    return model.predict_proba(np.ascontiguousarray(X, dtype="float32"))[:, 1]


def _asset_arrays(asset, horizon):
    """Validate one asset dict; return (features_df, ts_utc, y_dir, fwd_vol,
    label_end_ts, train_end_idx, train_end_ts)."""
    for key in ("symbol", "features", "close", "datetime", "train_end_idx"):
        if key not in asset:
            raise ValueError(f"asset missing required key '{key}'")
    feats = asset["features"]
    n = len(feats)
    close = pd.Series(asset["close"], dtype="float64").reset_index(drop=True)
    ts = pd.to_datetime(pd.Series(asset["datetime"]), utc=True).reset_index(drop=True)
    if not (len(close) == len(ts) == n):
        raise ValueError(
            f"asset {asset['symbol']}: features/close/datetime length mismatch "
            f"({n}/{len(close)}/{len(ts)})")
    y_dir, fwd_vol = make_targets(close, horizon)
    # label_end_ts(t) = ts(t + H); NaN where the label window leaves the data
    label_end_ts = ts.shift(-horizon)

    train_end_idx = int(asset["train_end_idx"])
    if not (0 < train_end_idx <= n):
        raise ValueError(
            f"asset {asset['symbol']}: train_end_idx {train_end_idx} out of (0, {n}]")
    if train_end_idx < n:
        train_end_ts = ts.iloc[train_end_idx]        # exclusive boundary row
    else:
        # features passed are train-only: boundary = one step past last row
        # pd.to_timedelta instead of pd.Timedelta(hours=...): the latter
        # triggers numpy>=2.5's "generic unit" DeprecationWarning inside
        # pandas (future hard error); to_timedelta with explicit unit is clean.
        train_end_ts = ts.iloc[-1] + pd.to_timedelta(1, unit="h")
    return dict(symbol=asset["symbol"], features=feats, ts=ts, y_dir=y_dir,
                fwd_vol=fwd_vol, label_end_ts=label_end_ts,
                train_end_idx=train_end_idx, train_end_ts=train_end_ts)


def _fold_train_rows(a, fold_start_ts, max_rows):
    """Eligible training rows for a fold: valid label AND label_end_ts STRICTLY
    before fold_start (tz-aware pandas comparison; NaT -> False).
    Returns (row_idx ndarray, capped bool)."""
    t_idx = pd.RangeIndex(len(a["y_dir"]))
    valid = a["y_dir"].notna() & (t_idx < a["train_end_idx"])
    elig = valid & (a["label_end_ts"] < fold_start_ts)
    idx = np.flatnonzero(elig.to_numpy())
    capped = False
    if max_rows and len(idx) > max_rows:
        # keep the MOST RECENT rows (largest t)
        idx = np.sort(idx)[-max_rows:]
        capped = True
    return idx, capped


def fit_global_walkforward(assets, cfg=None, horizon=None):
    """Purged global walk-forward OOF fit (contract section 3).

    Parameters
    ----------
    assets : list of {"symbol", "features" (DataFrame), "close" (Series),
        "datetime" (Series, UTC), "train_end_idx" (int)}. All fitting uses
        rows [0, train_end_idx) only. Rows past that (if provided) are never
        trained on nor OOF-scored.
    cfg : dict (flat, config/default.json-style) or None.
    horizon : optional explicit override of xgb_horizon.

    Returns (oof, final_models, metadata)
    -------
    oof : {symbol: DataFrame(index=0..n-1, columns=["xgb_dir_24","xgb_vol_24"])}
          NaN on warm-up rows (before first fold) and on skipped folds.
    final_models : {"dir_model", "vol_model", "feature_names", "vol_threshold",
                    "horizon"}
    metadata : seed, params, horizon, fold_hours, folds (per-fold start_ts /
          end_ts / n_train_rows / skipped / threshold / max_label_end_ts /
          reason), n_final_rows, feature_names, input_feature_names,
          threshold, schema_version=2, package_versions,
          -- temporal validity (computed from ACTUAL fitting rows, never manual):
          train_start_ts, train_cutoff_ts, max_label_end_ts (strictly after the
          last label included in the final refit), training_assets,
          target_definitions, purge_rule, training_config_fingerprint (=generation_
          id), xgb_valid_idx per asset, created_utc.
    """
    c = _cfg(cfg)
    if horizon is not None:
        c["xgb_horizon"] = int(horizon)
    H = int(c["xgb_horizon"])
    fold_hours = int(c["xgb_fold_hours"])
    min_hist = int(c["xgb_min_history"])
    max_rows = int(c["xgb_max_train_rows"])
    params = _xgb_params(c)
    step = pd.to_timedelta(fold_hours, unit="h")

    A = [_asset_arrays(a, H) for a in assets]
    if not A:
        raise ValueError("fit_global_walkforward: no assets")
    cols0 = list(A[0]["features"].columns)
    for a in A[1:]:
        if list(a["features"].columns) != cols0:
            raise ValueError(
                f"asset {a['symbol']}: feature columns differ across assets "
                f"(expected {cols0[:3]}..., got {list(a['features'].columns)[:3]}...)")

    min_train_end = min(a["train_end_ts"] for a in A)
    earliest = min(a["ts"].iloc[0] for a in A)

    # ---- enumerate fold starts on global wall-clock ------------------------
    fold_starts = []
    cand = earliest
    while cand < min_train_end:
        pooled = 0
        for a in A:
            t_idx = pd.RangeIndex(len(a["y_dir"]))
            valid = a["y_dir"].notna() & (t_idx < a["train_end_idx"])
            elig = valid & (a["label_end_ts"] < cand)
            pooled += int(elig.sum())
        if pooled >= min_hist:
            fold_starts.append(cand)
        cand = cand + step
    if not fold_starts:
        raise ValueError(
            "no fold qualifies: need >= xgb_min_history "
            f"({min_hist}) eligible pooled samples before min train_end "
            f"({min_train_end}); reduce min_history or provide more data")

    oof = {a["symbol"]: pd.DataFrame(
        {FEATURE_NAMES[0]: np.full(len(a["features"]), np.nan, dtype="float32"),
         FEATURE_NAMES[1]: np.full(len(a["features"]), np.nan, dtype="float32")}
    ) for a in A}
    fold_meta = []

    for fi, f_start in enumerate(fold_starts):
        f_end = f_start + step
        rows, sym_slices = [], []
        for a in A:
            idx, capped = _fold_train_rows(a, f_start, max_rows)
            sym_slices.append((a, idx))
            rows.append(idx)
        pooled_idx = np.concatenate(rows) if rows else np.array([], dtype=int)
        X_parts = [a["features"].iloc[idx].to_numpy(dtype="float32")
                   for a, idx in sym_slices]
        X = np.concatenate(X_parts, axis=0) if X_parts else np.empty((0, 0))
        yd = np.concatenate(
            [a["y_dir"].values[idx] for a, idx in sym_slices]).astype("int64")
        fv = np.concatenate(
            [a["fwd_vol"].values[idx] for a, idx in sym_slices]).astype("float64")

        entry = {"fold_id": fi, "start_ts": f_start.isoformat(),
                 "end_ts": f_end.isoformat(), "n_train_rows": int(len(pooled_idx)),
                 "skipped": False, "reason": "", "threshold": None}
        # cap reporting: recompute total uncapped for metadata honesty
        total_uncapped = sum(len(i) for _, i in sym_slices)
        entry["n_eligible_uncapped"] = int(total_uncapped)
        entry["capped"] = total_uncapped > len(pooled_idx)
        # purge invariant, exposed for tests: strict maturation before fold
        if len(pooled_idx):
            lab_ends = pd.concat(
                [a["label_end_ts"].iloc[idx] for a, idx in sym_slices if len(idx)])
            entry["max_label_end_ts"] = lab_ends.max().isoformat()

        classes = np.unique(yd)
        if len(classes) < 2 or len(pooled_idx) == 0:
            entry["skipped"] = True
            entry["reason"] = ("single_class" if len(classes) < 2 else "no_rows")
            fold_meta.append(entry)
            continue
        thr = float(np.nanmedian(fv))
        entry["threshold"] = thr
        yv = (fv > thr).astype("int64")

        dir_m = _fit_one(params, X, yd)
        vol_m = _fit_one(params, X, yv)

        for a in A:
            ts = a["ts"]
            in_fold = (ts >= f_start) & (ts < f_end) & (
                np.arange(len(ts)) < a["train_end_idx"])
            rows_f = np.flatnonzero(in_fold.values)
            if len(rows_f) == 0:
                continue
            Xf = a["features"].iloc[rows_f].to_numpy(dtype="float32")
            oof[a["symbol"]].iloc[rows_f, 0] = _proba(dir_m, Xf).astype("float32")
            oof[a["symbol"]].iloc[rows_f, 1] = _proba(vol_m, Xf).astype("float32")
        fold_meta.append(entry)

    # ---- final artifact: refit on ALL eligible train rows ------------------
    final_parts, yd_all, fv_all = [], [], []
    for a in A:
        t_idx = pd.RangeIndex(len(a["y_dir"]))
        valid = a["y_dir"].notna() & (t_idx < a["train_end_idx"])
        elig = valid & (a["label_end_ts"] < min_train_end)
        idx = np.flatnonzero(elig.to_numpy())
        final_parts.append((a, idx))
        yd_all.append(a["y_dir"].values[idx])
        fv_all.append(a["fwd_vol"].values[idx])
    X_all = np.concatenate(
        [a["features"].iloc[idx].to_numpy(dtype="float32") for a, idx in final_parts],
        axis=0)
    yd_all = np.concatenate(yd_all).astype("int64")
    fv_all = np.concatenate(fv_all).astype("float64")
    if len(np.unique(yd_all)) < 2:
        raise ValueError(
            "final refit: y_dir has a single class -- refusing to build a "
            "constant-probability artifact (hard error, no fallback)")
    final_thr = float(np.nanmedian(fv_all))
    dir_model = _fit_one(params, X_all, yd_all)
    vol_model = _fit_one(params, X_all, (fv_all > final_thr).astype("int64"))

    # ---- temporal validity, computed from the ACTUAL fitting rows ---------
    # NEVER manual constants: every value below is derived from the rows that
    # entered the final refit (contract v2 section 3.1 / temporal section).
    included = [a["label_end_ts"].iloc[idx] for a, idx in final_parts if len(idx)]
    if not included:
        raise ValueError("final refit: no eligible rows at all")
    max_label_end = pd.concat(included).max()
    train_start = min(a["ts"].iloc[0] for a in A)
    # hash the SAME params dict the metadata exposes (verbosity stripped) so
    # the fingerprint is reproducible from metadata alone
    fingerprint = _config_fingerprint(
        params={k: v for k, v in params.items() if k != "verbosity"},
        seed=c["xgb_random_seed"], horizon=H,
        fold_hours=fold_hours, max_train_rows=max_rows, min_history=min_hist)

    xgb_valid_idx = {}
    for a in A:
        col = oof[a["symbol"]][FEATURE_NAMES[0]].values
        nz = np.flatnonzero(~np.isnan(col))
        xgb_valid_idx[a["symbol"]] = int(nz[0]) if len(nz) else -1

    final_models = {
        "dir_model": dir_model,
        "vol_model": vol_model,
        "feature_names": list(FEATURE_NAMES),
        "input_feature_names": list(cols0),
        "vol_threshold": final_thr,
        "horizon": H,
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(c["xgb_random_seed"]),
        "params": {k: v for k, v in params.items() if k != "verbosity"},
        "horizon": H,
        "fold_hours": fold_hours,
        "min_history": min_hist,
        "max_train_rows": max_rows,
        "folds": fold_meta,
        "n_final_rows": int(len(yd_all)),
        "total_oof_rows": int(sum(f["n_train_rows"] for f in fold_meta)),
        "n_assets": len(A),
        "feature_names": list(FEATURE_NAMES),
        "input_feature_names": list(cols0),
        "threshold": final_thr,
        "xgb_valid_idx": xgb_valid_idx,
        # ---- temporal validity (section 3.1) ------------------------------
        # train_start_ts / train_cutoff_ts / max_label_end_ts are computed
        # from the rows ACTUALLY included in the final refit -- never manual
        # constants. Unseen evaluation is valid ONLY strictly AFTER
        # max_label_end_ts (dataset.py Stage B enforces this).
        "train_start_ts": train_start.isoformat(),
        "train_cutoff_ts": min_train_end.isoformat(),
        "max_label_end_ts": max_label_end.isoformat(),
        "training_assets": sorted(a["symbol"] for a in A),
        "target_definitions": {
            "y_dir": "1 if close[t+H] > close[t] else 0 (NaN for last H rows)",
            "y_vol": ("std (ddof=1) of hourly log-returns t+1..t+H; "
                      "high-vol label = fwd_vol > median of the fold-eligible "
                      "targets (final refit: median of ALL eligible targets)"),
        },
        "purge_rule": ("label_end_ts(t) = ts(t + HORIZON); a row is eligible "
                       "for a fold / the final refit iff its label FULLY "
                       "MATURED STRICTLY BEFORE the fold start / min train "
                       "end (strict inequality, tz-aware)"),
        "training_config_fingerprint": fingerprint,
        "generation_id": fingerprint,
        "schema_version_note": "targets y_dir/fwd_vol per contract v2 section 1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": _pkg_versions(),
    }
    return oof, final_models, metadata


def _config_fingerprint(params, seed, horizon, fold_hours, max_train_rows,
                        min_history):
    """sha1 identity of the training configuration (+ data-derived bounds
    via the caller's metadata, not here). Deterministic across runs."""
    blob = json.dumps(
        {"params": params, "seed": int(seed), "horizon": int(horizon),
         "fold_hours": int(fold_hours), "max_train_rows": int(max_train_rows),
         "min_history": int(min_history)},
        sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()


def _pkg_versions():
    import joblib
    import xgboost
    return {
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "python": sys.version.split()[0],
    }


def predict_with_artifact(final_models, features: pd.DataFrame) -> pd.DataFrame:
    """Score rows (val/test/unseen/live) with the FROZEN final artifact.

    Causal by construction: trees score each row from that row's own feature
    values only. `features` must contain the input feature columns the models
    were trained on (final_models['input_feature_names']). Returns DataFrame
    with columns xgb_dir_24 / xgb_vol_24.
    """
    names = final_models.get("input_feature_names")
    if names is None:
        raise FeatureSchemaError(
            "artifact lacks input_feature_names -- rebuild required")
    missing = [c for c in names if c not in features.columns]
    if missing:
        raise FeatureSchemaError(
            f"features missing {len(missing)} training columns: {missing[:5]}...")
    X = features[names].to_numpy(dtype="float32")
    out = pd.DataFrame(index=features.index)
    out[FEATURE_NAMES[0]] = _proba(final_models["dir_model"], X).astype("float32")
    out[FEATURE_NAMES[1]] = _proba(final_models["vol_model"], X).astype("float32")
    return out


def save_global_artifact(path, models, metadata):
    """Atomic save: write temp file then os.replace. Raises on bad metadata."""
    _validate_metadata(metadata)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".joblib.tmp")
    os.close(fd)
    try:
        import joblib
        joblib.dump({"models": models, "metadata": metadata}, tmp)
        os.replace(tmp, path)          # atomic on POSIX (same directory)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def _validate_metadata(metadata, require_cutoff=True):
    if not isinstance(metadata, dict):
        raise FeatureSchemaError("artifact metadata is not a dict")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise FeatureSchemaError(
            f"schema_version mismatch: expected {SCHEMA_VERSION}, "
            f"got {metadata.get('schema_version')!r}")
    h = metadata.get("horizon")
    if not isinstance(h, int) or h <= 0:
        raise FeatureSchemaError(f"horizon invalid: {h!r}")
    fn = metadata.get("feature_names")
    if fn != FEATURE_NAMES:
        raise FeatureSchemaError(
            f"feature_names mismatch: expected {FEATURE_NAMES}, got {fn!r}")
    # ---- temporal validity (section 3.1) --------------------------------
    if "max_label_end_ts" not in metadata or metadata["max_label_end_ts"] is None:
        if require_cutoff:
            raise FeatureSchemaError(
                "artifact metadata lacks max_label_end_ts (legacy artifact "
                "built before the temporal-validity requirement): the "
                "causal cutoff is UNKNOWN, so unseen/evaluation use is "
                "UNAVAILABLE. Rebuild the dataset, or load explicitly with "
                "load_global_artifact(path, require_cutoff=False) and fail "
                "loudly on cutoff=None -- never assume a cutoff.")
        metadata["max_label_end_ts"] = None  # explicit legacy marker
    else:
        try:
            ts = pd.Timestamp(metadata["max_label_end_ts"])
        except (TypeError, ValueError) as e:
            raise FeatureSchemaError(
                f"max_label_end_ts unparseable: "
                f"{metadata['max_label_end_ts']!r} ({e})") from e
        if pd.isna(ts):
            raise FeatureSchemaError(
                f"max_label_end_ts is NaT -- invalid artifact metadata")
    return metadata


def load_global_artifact(path, require_cutoff=True):
    """Load + validate. Raises FeatureSchemaError on any mismatch.

    require_cutoff=True (DEFAULT): the artifact MUST carry a valid
    max_label_end_ts (the causal cutoff of its final refit). Artifacts
    missing it are legacy and rejected loudly.

    require_cutoff=False (EXPLICIT legacy compatibility path only): a
    missing cutoff is returned as metadata["max_label_end_ts"] = None.
    Callers feeding unseen evaluation MUST treat cutoff=None as
    "unseen evaluation unavailable" and FAIL LOUDLY -- never silently
    assume a cutoff (e.g. 0 or 'beginning of time').
    """
    import joblib
    if not os.path.exists(path):
        raise FeatureSchemaError(f"xgb artifact not found: {path}")
    try:
        blob = joblib.load(path)
    except Exception as e:  # corrupt file
        raise FeatureSchemaError(f"xgb artifact unreadable: {path} ({e})") from e
    if not (isinstance(blob, dict) and "metadata" in blob and "models" in blob):
        raise FeatureSchemaError(f"xgb artifact malformed: {path}")
    _validate_metadata(blob["metadata"], require_cutoff=require_cutoff)
    return blob["models"], blob["metadata"]
