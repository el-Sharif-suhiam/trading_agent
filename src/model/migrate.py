"""Legacy -> schema v2 checkpoint migration (name-based column correspondence).

Contract v2 §5/§6. The pre-repair checkpoints were trained on the OLD
observation layout:

    legacy obs (100 cols) = [92 base | xgb_dir_24, xgb_edge, xgb_vol | 5 state]
    v2 obs     (99 cols)  = [92 base | xgb_dir_24, xgb_vol_24           | 5 state]

(the old tail order is VERIFIED from the data/processed CSV headers; the
base 92 names are identical old-vs-new, contract §1). The migration maps
every NEW obs column to an OLD source column BY NAME:

  * exact name match (92 base + xgb_dir_24 + 5 state cols), or
  * the documented rename XGB_RENAME: xgb_vol_24 <- xgb_vol (same feature,
    renamed in v2; its TARGET was corrected — the weight is structurally
    valid but semantically stale; continued training re-adapts it).

The ONLY dropped legacy column is `xgb_edge` — explicitly named, redundant
(2*dir-1, contract §1 abolition). Nothing is silently dropped: any new
column without an old source raises CheckpointCompatError listing the
missing names. Nothing is fabricated: no zero-fill, no invented columns.

The architecture is UNCHANGED (encoder 256, hidden 256, 3 GRU layers):
only `encoder.0.weight`'s input width shrinks 100 -> 99. All other
parameters (GRU, policy, value, reviewer, frame_gate, biases) copy
verbatim. The migrated checkpoint is stamped with contract-§5 v2 metadata
(feature names, schema version, REAL xgb artifact sha1) and verified by a
strict load into a freshly-built model before it is saved.

Usage:
    python -m src.model.migrate \
        --checkpoint models/latest.pt --out models/latest_v2.pt \
        --new-processed data/processed_v2 [--old-processed data/processed] \
        [--config config/default.json] [--dry-run]
"""
import argparse
import json
import os

import torch

from .agent import TradingAgent
from .ckpt import (CheckpointCompatError, build_ckpt_metadata,
                   strip_orig_mod)

PORTFOLIO_STATE_COUNT = 5
# state columns, in order (environment.py: n_state = 5)
LEGACY_STATE_NAMES = ["position", "pnl", "drawdown", "timefrac", "frame"]
# legacy market tail after the 92 base features (VERIFIED old header order)
LEGACY_XGB_TAIL = ["xgb_dir_24", "xgb_edge", "xgb_vol"]
# v2 renames: new name -> legacy source name
XGB_RENAME = {"xgb_vol_24": "xgb_vol"}
BASE_FEATURE_COUNT = 92  # contract §1: base causal features, UNCHANGED
# the ONLY feature names eligible for --reset-feature (ablation): the v2
# xgb columns. Base causal features and portfolio-state columns are
# NEVER reset — they carry real learned meaning; the xgb columns are the
# ones whose TARGET was redefined in v2 (stale migrated weights).
RESETTABLE_FEATURES = ("xgb_dir_24", "xgb_vol_24")


def resolve_reset_indices(new_market_names, reset_features):
    """Indices of the named features in the NEW market layout, for ablation.

    Only v2 xgb features may be reset (RESETTABLE_FEATURES). A base or
    state column — or any unknown name — raises a CLEAR error: an ablation
    that quietly zeroed a real market feature would corrupt the model.
    """
    names = list(new_market_names)
    idxs = []
    for name in reset_features:
        if name not in RESETTABLE_FEATURES:
            raise CheckpointCompatError(
                f"reset-feature '{name}' is not a v2 xgb feature. Only "
                f"{list(RESETTABLE_FEATURES)} may be reset — base causal "
                "features and portfolio-state columns are protected (their "
                "weights carry real learned meaning; the xgb targets were "
                "redefined in schema v2).")
        if name not in names:
            raise CheckpointCompatError(
                f"reset-feature '{name}' not found in the new feature_names "
                f"(len {len(names)}) — schema mismatch")
        idxs.append(names.index(name))
    if not idxs:
        raise CheckpointCompatError("reset-feature: empty list after filtering")
    return sorted(set(idxs))


def legacy_market_names(new_market_names, old_processed=None):
    """Ordered legacy market-feature names (95 for the pre-v2 build).

    Authoritative source: the header of an OLD processed CSV (data/
    processed/<asset>_features.csv). Fallback (old dir gone): the 92 base
    names (identical old-vs-new, verified) + LEGACY_XGB_TAIL.
    """
    if old_processed:
        import pandas as pd
        for f in sorted(os.listdir(old_processed)):
            if f.endswith("_features.csv"):
                head = pd.read_csv(os.path.join(old_processed, f), nrows=0)
                names = [c for c in head.columns
                         if c not in ("datetime", "close")]
                return names
    return list(new_market_names)[:BASE_FEATURE_COUNT] + LEGACY_XGB_TAIL


def build_column_map(old_market, new_market):
    """old-obs column indices for every new-obs column, BY NAME.

    Returns (idx_list, dropped_legacy_names). Raises CheckpointCompatError
    listing any new column with no legacy source (never fabricated).
    """
    old_obs = list(old_market) + LEGACY_STATE_NAMES
    new_obs = list(new_market) + LEGACY_STATE_NAMES
    old_pos = {n: i for i, n in enumerate(old_obs)}
    idx, missing = [], []
    for n in new_obs:
        if n in old_pos:
            idx.append(old_pos[n])
        elif n in XGB_RENAME and XGB_RENAME[n] in old_pos:
            idx.append(old_pos[XGB_RENAME[n]])
        else:
            missing.append(n)
    if missing:
        raise CheckpointCompatError(
            f"checkpoint migration: {len(missing)} new obs columns have no "
            f"legacy source: {missing} (never fabricated — abort)")
    selected = {old_obs[i] for i in idx}
    dropped = [n for n in old_obs if n not in selected]
    return idx, dropped


def _migrate_optimizer(opt_sd, param_shapes, idx, old_dim):
    """Migrate Adam state to the sliced input width.

    param_shapes: name -> new param shape (from the migrated model's
    named_parameters order, which is exactly the optimizer's param-idx
    order — verified: idx 0 == encoder.0.weight). Momentum tensors of the
    sliced layer are column-sliced with the SAME name-based idx; every
    other tensor must already match its param shape. Any unexpected shape
    raises loudly — momentum is never silently dropped or faked.
    """
    names = list(param_shapes)
    new_opt = {"param_groups": opt_sd.get("param_groups", []), "state": {}}
    for pidx, entry in opt_sd.get("state", {}).items():
        if not isinstance(pidx, int) or pidx >= len(names):
            raise CheckpointCompatError(
                f"optimizer state idx {pidx!r} out of range "
                f"({len(names)} params) — abort")
        name = names[pidx]
        target = param_shapes[name]
        e = dict(entry)
        for k in ("exp_avg", "exp_avg_sq"):
            t = e.get(k)
            if t is None:
                continue
            if tuple(t.shape) == target:
                continue
            if t.dim() == 2 and t.shape[1] == old_dim and \
                    target[1] == len(idx) and target[0] == t.shape[0]:
                e[k] = t[:, idx].contiguous()
                continue
            raise CheckpointCompatError(
                f"optimizer state {name}.{k} shape {tuple(t.shape)} has no "
                f"migration to param shape {target} — abort (never "
                "silently dropped)")
        new_opt["state"][pidx] = e
    return new_opt


def migrate_checkpoint(ckpt_path, out_path, new_market_names, cfg,
                       old_processed=None, xgb_artifact_id=None,
                       dry_run=False, reset_features=None):
    """Migrate one legacy checkpoint to schema v2. Returns a report dict.

    reset_features (ablation variant B): optional list of v2 xgb feature
    NAMES (see resolve_reset_indices). After the normal slice migration,
    the input-column weights of encoder.0.weight for those features are
    zeroed AND the matching Adam momentum columns (exp_avg/exp_avg_sq) at
    the same input indices — so stale momentum cannot reintroduce the old
    (wrong-target) direction on the first steps. Bias untouched; every
    other parameter bit-identical to the un-ablated migration.
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = strip_orig_mod(ck.get("model", ck.get("state_dict", {})))
    w = state["encoder.0.weight"]
    old_dim = int(w.shape[1])
    old_market = legacy_market_names(new_market_names, old_processed)
    if len(old_market) != old_dim - PORTFOLIO_STATE_COUNT:
        raise CheckpointCompatError(
            f"{ckpt_path}: legacy market width {len(old_market)} != "
            f"encoder input - state ({old_dim - PORTFOLIO_STATE_COUNT})")
    idx, dropped = build_column_map(old_market, new_market_names)
    new_state = dict(state)
    new_state["encoder.0.weight"] = w[:, idx].contiguous()

    # ablation variant B: zero the named feature's input columns AFTER the
    # slice (indices are in the NEW layout, resolved by NAME — never position)
    reset_idx = resolve_reset_indices(new_market_names, reset_features) \
        if reset_features else []
    if reset_idx:
        new_state["encoder.0.weight"][:, reset_idx] = 0.0

    meta = build_ckpt_metadata(
        feature_names=new_market_names,
        market_count=len(new_market_names),
        state_count=PORTFOLIO_STATE_COUNT,
        cfg=cfg,
        xgb_artifact_id=xgb_artifact_id,
        arch_version="v3")

    # verify: strict load into a freshly-built v2 model (contract §5)
    model = TradingAgent(len(new_market_names) + PORTFOLIO_STATE_COUNT,
                         cfg.get("encoder_size", 256),
                         cfg.get("hidden_size", 256),
                         cfg.get("num_gru_layers", 3))
    model.load_state_dict(new_state, strict=True)

    new_ck = dict(ck)
    new_ck["model"] = new_state
    new_ck["feature_count"] = len(new_market_names)
    new_ck.update(meta)

    # optimizer state: the trainer restores it verbatim on resume — the
    # sliced input layer's Adam momentum must be sliced with the SAME idx
    # or the first opt.step() crashes (100-wide momentum vs 99-wide grads)
    opt_migrated = False
    if isinstance(ck.get("optimizer"), dict):
        param_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
        new_ck["optimizer"] = _migrate_optimizer(
            ck["optimizer"], param_shapes, idx, old_dim)
        opt_migrated = True
        if reset_idx:
            # momentum zeroed at the SAME new-layout input indices, or the
            # first opt.step() would rebuild the stale column direction
            names = list(param_shapes)
            i_enc = names.index("encoder.0.weight")
            entry = new_ck["optimizer"]["state"].get(i_enc)
            if entry is None:
                raise CheckpointCompatError(
                    "reset-feature: optimizer state has no entry for "
                    "encoder.0.weight — cannot zero its momentum")
            for k in ("exp_avg", "exp_avg_sq"):
                t = entry.get(k)
                if t is not None:
                    t[:, reset_idx] = 0.0

    report = {
        "ckpt": ckpt_path, "out": out_path,
        "old_dim": old_dim, "new_dim": len(new_market_names) + PORTFOLIO_STATE_COUNT,
        "dropped_legacy_cols": dropped,
        "update": ck.get("update"), "artifact_id": xgb_artifact_id,
        "schema_version": meta["feature_schema_version"],
        "optimizer_migrated": opt_migrated,
        "reset_features": list(reset_features or []),
        "reset_feature_indices": reset_idx,
    }
    if not dry_run:
        d = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(d, exist_ok=True)
        tmp = out_path + ".tmp"
        torch.save(new_ck, tmp)
        os.replace(tmp, out_path)   # atomic; never overwrites the original
    report["dry_run"] = dry_run
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--new-processed", default="data/processed_v2")
    p.add_argument("--old-processed", default="data/processed")
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reset-feature", action="append", default=[],
                   metavar="NAME",
                   help="ablation variant B: zero the named v2 xgb feature's "
                        "input weights + Adam momentum columns after the "
                        "slice migration (repeatable; only xgb_dir_24 / "
                        "xgb_vol_24 allowed)")
    a = p.parse_args()
    cfg = json.load(open(a.config))
    schema = json.load(open(os.path.join(a.new_processed,
                                         "feature_schema.json")))
    names = schema["feature_names"]
    rep = migrate_checkpoint(a.checkpoint, a.out, names, cfg,
                             old_processed=a.old_processed,
                             xgb_artifact_id=schema["xgb"].get("artifact_id"),
                             dry_run=a.dry_run,
                             reset_features=a.reset_feature)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
