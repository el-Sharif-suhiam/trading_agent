"""Live feature pipeline — incremental, contract v2 section 7.

Feeds raw closed candles in and emits EXACTLY the model's training diet:
94 scaled market columns (92 causal FeatureEngine cols + xgb_dir_24 +
xgb_vol_24 from the ONE frozen global artifact) — the 5 portfolio-state
columns are appended later by the env, never here.

Key contract points:
  - feature_schema.json (data/processed) is validated EXACTLY when present:
    the produced column ORDER must equal schema['feature_names'] — not just
    the count. Mismatch -> FeatureSchemaError (never a silent reorder).
  - the xgb global artifact is loaded ONCE via load_global_artifact; a
    missing/incompatible artifact is a HARD ERROR (FeatureSchemaError) —
    the old zeros fallback is ABOLISHED (contract v2 section 3).
    Config xgb_enabled=false opts into a documented 92-column diet with no
    xgb columns at all (debugging only — model input size changes), and a
    LEGACY processed dir with no feature_schema.json at all runs as the
    same diet with a loud warning (a v2 dir is always strict).
  - warm_start(): ONE batch transform over the full history + raw buffer
    (last PIPELINE_BUFFER rows) kept for incremental appends.
  - append(): IDEMPOTENT and ordered. A row whose datetime is <= the last
    seen datetime is a NO-OP (status 'duplicate' or 'out_of_order' on
    self.last_append_status[symbol]). A new candle recomputes features over
    the 4096-row buffer and takes the LAST row only — O(constant) per
    candle, not O(history).

Tail-error note (documented tolerance 1e-6, contract section 7): the only
history-length-dependent math in FeatureEngine is recursive EWM (ewm
adjust=False: contribution of row k to the tail decays as (1-alpha)^k, at
4096 rows < 1e-9 for every alpha used) and rolling windows (longest is 200
<< 4096). cumsum-based obv_z is offset-invariant (rolling mean/std cancel
the cumsum constant). The 8 cycle_phase/cycle_phase_cos columns depend on
the ABSOLUTE row index, so they are recomputed exactly from the global row
counter — batch and incremental paths agree to floating-point identity on
those columns.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

from ..features.engine import FeatureEngine
from ..features.xgb_ensemble import (
    FEATURE_NAMES as XGB_FEATURE_NAMES,
    FeatureSchemaError,
    load_global_artifact,
    predict_with_artifact,
)

PIPELINE_BUFFER = 4096          # raw rows kept for incremental features
_CYCLE_NS = (24, 48, 96, 168)   # FeatureEngine cycle columns (absolute index)
_TAIL_TOLERANCE = 1e-6          # documented incremental-vs-batch tolerance
SCHEMA_VERSION = 2


def _cycle_phase_row(global_idx):
    """Exact cycle_phase_{n}/cycle_phase_cos_{n} values for one absolute row
    index (FeatureEngine uses np.arange(len(x)) % n on the FULL history)."""
    vals = {}
    for n in _CYCLE_NS:
        ph = 2.0 * np.pi * ((global_idx % n) / n)
        vals[f"cycle_phase_{n}"] = np.sin(ph)
        vals[f"cycle_phase_cos_{n}"] = np.cos(ph)
    return vals


def _probe_raw(n=8):
    """Minimal well-formed raw frame for the construction-time column-order
    probe (values irrelevant; only the engine's column ORDER matters)."""
    t = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    c = np.linspace(100.0, 101.0, n)
    return pd.DataFrame({"datetime": t, "open": c * .99, "high": c * 1.01,
                         "low": c * .98, "close": c, "volume": np.ones(n)})


class LivePipeline:
    def __init__(self, processed_dir="data/processed", xgb_dir=None,
                 config_path="config/default.json"):
        cfg = {}
        if os.path.exists(config_path):
            with open(config_path) as fh:
                cfg = json.load(fh)
        self.window = cfg.get("window", 160)
        self.xgb_enabled = bool(cfg.get("xgb_enabled", True))
        self.engine = FeatureEngine()

        scaler_path = os.path.join(processed_dir, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FeatureSchemaError(
                f"scaler not found: {scaler_path} — run dataset build first")
        self.scaler = joblib.load(scaler_path)

        schema_path = os.path.join(processed_dir, "feature_schema.json")
        schema = None
        if os.path.exists(schema_path):
            with open(schema_path) as fh:
                schema = json.load(fh)

        # ---- exact feature-name validation (ORDER equality, not count) ----
        if schema is not None:
            self.feature_names = list(schema["feature_names"])
            expected_market = int(schema["market_feature_count"])
            if self.xgb_enabled and expected_market != 94:
                raise FeatureSchemaError(
                    f"schema market_feature_count={expected_market} but "
                    "xgb_enabled=true expects 94 — rebuild the dataset")
            if not self.xgb_enabled and expected_market != 92:
                raise FeatureSchemaError(
                    f"schema market_feature_count={expected_market} but "
                    "xgb_enabled=false expects 92 — rebuild the dataset")
        else:
            # LEGACY processed dir (pre-v2, no feature_schema.json): run as
            # the documented 92-column diet with NO xgb columns and a loud
            # warning. A v2 dir (schema present) is STRICT: missing artifact
            # there is a hard error (test_missing_artifact_hard_error).
            self.feature_names = self._legacy_feature_names(processed_dir)
            self.xgb_enabled = False
            print("[LivePipeline][warn] feature_schema.json missing — "
                  f"legacy {len(self.feature_names)}-column diet WITHOUT xgb "
                  "(run a v2 dataset build for the real training diet)")

        n_expected = getattr(self.scaler, "n_features_in_", None)
        if n_expected is not None and n_expected != len(self.feature_names):
            raise FeatureSchemaError(
                f"scaler expects {n_expected} features but schema lists "
                f"{len(self.feature_names)} — rebuild the dataset")

        # ---- base-name ORDER probe: the engine's own column order must
        # equal the schema's base prefix EXACTLY (catches a tampered/
        # hand-edited schema at construction, not at first append)
        probe = self.engine.transform(_probe_raw())
        base_names = list(probe.columns)
        expected_base = (self.feature_names[:-len(XGB_FEATURE_NAMES)]
                         if self.xgb_enabled else list(self.feature_names))
        if base_names != expected_base:
            diff = next((a for a, b in zip(base_names, expected_base)
                         if a != b), "?")
            raise FeatureSchemaError(
                f"schema base feature ORDER differs from the FeatureEngine "
                f"(first diff: schema={diff!r}) — never reorder silently; "
                "rebuild the dataset")

        self._cols = list(self.feature_names)

        # ---- xgb artifact: loaded ONCE, hard error when absent ------------
        self._xgb = None
        if self.xgb_enabled:
            paths = [os.path.join(processed_dir, "xgb_global.joblib")]
            if xgb_dir:
                paths.insert(0, os.path.join(xgb_dir, "xgb_global.joblib"))
            for p in paths:
                if os.path.exists(p):
                    self._xgb = load_global_artifact(p)  # validates schema
                    break
            if self._xgb is None:
                raise FeatureSchemaError(
                    "xgb global artifact not found (looked in: "
                    f"{', '.join(paths)}) — run dataset build first; the "
                    "zeros fallback is abolished (contract v2 section 3)")

        # ---- per-symbol state --------------------------------------------
        self._raw_cache = {}      # symbol -> {"df": buffer, "dropped": int,
        #                                     "total": int, "last_dt": ts}
        self._scaled_cache = {}   # symbol -> {"arr", "close"}   (LiveEnv diet)
        # legacy alias consumed by paper_trader._new_candles_for (raw_rows)
        self._feat_cache = {}     # symbol -> {"raw_rows": int}
        self.last_append_status = {}  # symbol -> "new"|"duplicate"|"out_of_order"

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _legacy_feature_names(processed_dir):
        import glob
        files = sorted(glob.glob(os.path.join(processed_dir,
                                              "*_features.csv")))
        if not files:
            raise FeatureSchemaError(
                "no processed feature CSVs — run dataset build first")
        head = pd.read_csv(files[0], nrows=1)
        return [c for c in head.columns if c not in ("datetime", "close")]

    def _base_names(self):
        if self.xgb_enabled:
            return self.feature_names[:-len(XGB_FEATURE_NAMES)]
        return list(self.feature_names)

    # ------------------------------------------------------------ warm start
    def warm_start(self, symbol, raw_df):
        """Bulk-load existing history in one shot (batch transform + batch
        xgb + batch scale). Keeps the raw buffer (last PIPELINE_BUFFER rows)
        for O(constant) appends afterwards."""
        symbol = symbol.upper()
        raw = raw_df.sort_values("datetime").drop_duplicates(
            "datetime").reset_index(drop=True)
        if not len(raw):
            raise FeatureSchemaError(
                f"warm_start({symbol}): empty raw frame")

        feats = self.engine.transform(raw)          # 92 base cols
        if self.xgb_enabled:
            models, _ = self._xgb
            sig = predict_with_artifact(models, feats)   # valid from row 0
            feats = pd.concat([feats, sig.reset_index(drop=True)], axis=1)
        # EXACT ORDER equality against the schema — never a silent reorder
        if list(feats.columns) != self._cols:
            got, want = list(feats.columns), self._cols
            diff = next((a for a, b in zip(got, want) if a != b), "?")
            raise FeatureSchemaError(
                f"produced feature column order differs from schema "
                f"(first diff: got {diff!r}, expected "
                f"{want[got.index(diff)] if diff in got else '?'}!) — "
                "rebuild the dataset")
        feats = feats[self._cols]

        z = self.scaler.transform(feats.values.astype(np.float32))
        self._scaled_cache[symbol] = {"arr": z.astype(np.float32),
                                      "close": raw.close.values.astype(
                                          np.float64)}

        buf = raw.iloc[-PIPELINE_BUFFER:].reset_index(drop=True)
        dropped = len(raw) - len(buf)
        self._raw_cache[symbol] = {
            "df": buf, "dropped": int(dropped), "total": int(len(raw)),
            "last_dt": pd.Timestamp(raw.datetime.iloc[-1])}
        self._feat_cache[symbol] = {"raw_rows": int(len(raw))}
        return self._scaled_cache[symbol]["arr"], \
            self._scaled_cache[symbol]["close"]

    # ---------------------------------------------------------------- append
    def append(self, symbol, raw_row):
        """Feed one closed candle. Returns (scaled array [rows, F], close
        prices array) — the ARRAYS the LiveEnv grows on (unchanged shape
        contract). Idempotent: a row at or before the last seen datetime is
        a no-op; check self.last_append_status[symbol] for
        'new' / 'duplicate' / 'out_of_order'."""
        symbol = symbol.upper()
        sc = self._scaled_cache.get(symbol)
        if sc is None:
            raise FeatureSchemaError(
                f"append({symbol}) before warm_start — feed history first")
        rc = self._raw_cache[symbol]
        dt = pd.Timestamp(raw_row["datetime"])
        if rc["last_dt"] is not None and dt <= rc["last_dt"]:
            self.last_append_status[symbol] = \
                "duplicate" if dt == rc["last_dt"] else "out_of_order"
            return sc["arr"], sc["close"]

        # -- new candle: push into the raw buffer (trimmed, O(1) amortized) --
        row = pd.DataFrame([raw_row])
        row["datetime"] = pd.to_datetime(row["datetime"])
        buf = pd.concat([rc["df"], row], ignore_index=True)
        if len(buf) > PIPELINE_BUFFER:
            rc["dropped"] += len(buf) - PIPELINE_BUFFER
            buf = buf.iloc[-PIPELINE_BUFFER:].reset_index(drop=True)
        rc["df"] = buf
        rc["total"] += 1
        rc["last_dt"] = dt
        self._feat_cache[symbol] = {"raw_rows": int(rc["total"])}

        # -- features for the LAST row only, over the fixed buffer ----------
        feats = self.engine.transform(buf)
        last = feats.iloc[-1:].reset_index(drop=True)
        # absolute-index columns must use the GLOBAL row counter (both modes:
        # cycle_phase lives in the 92 base cols, independent of xgb)
        g = rc["total"] - 1
        for cname, v in _cycle_phase_row(g).items():
            last[cname] = v
        # -- xgb single-row prediction from the frozen artifact --------------
        if self.xgb_enabled:
            models, _ = self._xgb
            sig = predict_with_artifact(models, last)   # 1 row, 2 cols
            for c in XGB_FEATURE_NAMES:
                last[c] = float(sig.iloc[0][c])
        # -- scale + append ONE row ------------------------------------------
        if list(last.columns) != self._cols:
            raise FeatureSchemaError(
                "produced feature column order differs from schema — "
                "rebuild the dataset")
        last = last[self._cols]
        z = self.scaler.transform(last.to_numpy(dtype=np.float32))
        sc["arr"] = np.vstack([sc["arr"], z[0].astype(np.float32)])
        sc["close"] = np.append(sc["close"], float(raw_row["close"]))
        self.last_append_status[symbol] = "new"
        return sc["arr"], sc["close"]

    def ready(self, symbol):
        """Do we have enough history for a full observation? (fine window +
        weekly frame reach = 168*8 candles, same margin as dataset.sample)"""
        sc = self._scaled_cache.get(symbol.upper())
        return sc is not None and sc["arr"].shape[0] >= 1344
