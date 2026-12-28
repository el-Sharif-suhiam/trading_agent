"""Checkpoint compatibility utilities.

torch.compile renames every state_dict key with a `_orig_mod.` prefix, so a
checkpoint may come from a compiled OR an eager session — and the reader
(evaluate / backtest / harness) may be running the other way. Every module
that loads a saved model MUST go through here; the duplicated strip logic
that existed before broke the documented evaluation gates (evaluate.py
crashed with missing/unexpected keys on any post-compile checkpoint).

Contract v2 (docs/CONTRACT_v2.md §5) adds schema-aware validation: every
checkpoint carries feature metadata (feature_schema_version, feature_names,
market_feature_count, portfolio_state_count, state_dim, arch_version,
xgb_artifact_id) and every loader verifies the model's real input dim against
it — a mismatch must produce a CLEAR diagnostic, never a raw torch tensor
error.
"""

_PREFIX = "_orig_mod."

# contract v2 constants
FEATURE_SCHEMA_VERSION = 2
PORTFOLIO_STATE_COUNT = 5

# metadata keys a schema-v2 checkpoint must carry (contract §5)
_METADATA_KEYS = (
    "feature_schema_version", "feature_names", "market_feature_count",
    "portfolio_state_count", "state_dim", "arch_version", "xgb_artifact_id",
)


class CheckpointCompatError(Exception):
    """Raised when a checkpoint cannot be reconciled with the target model.

    The message always states expected vs got (and the checkpoint path when
    known) so the operator sees a diagnosis, not a torch stack trace.
    """


# ---------- prefix normalization (unchanged public behavior) ----------

def strip_orig_mod(state):
    """Remove the torch.compile `_orig_mod.` prefix from every key (idempotent)."""
    return {k[len(_PREFIX):] if k.startswith(_PREFIX) else k: v for k, v in state.items()}


def add_orig_mod(state):
    """Add the torch.compile `_orig_mod.` prefix to every key."""
    return {f"{_PREFIX}{k}": v for k, v in state.items()}


# ---------- dimension introspection ----------

def first_linear_in_features(model):
    """Input dim of the model's first nn.Linear (None if no Linear exists).

    For every arch in this project the encoder's first Linear consumes the
    full observation row (market features + portfolio state), so its
    in_features IS the observation/state dim.
    """
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)
    return None


def state_dict_input_dim(state):
    """Input dim of the first Linear layer inside a raw state_dict (None if absent)."""
    for key in ("encoder.0.weight", "encoder.weight"):
        for k in (key, f"{_PREFIX}{key}"):
            v = state.get(k)
            if v is not None and hasattr(v, "shape") and v.dim() == 2:
                return int(v.shape[1])
    return None


def state_dict_problems(reference_sd, candidate_sd):
    """Diff two state_dicts BEFORE loading: returns a list of human-readable
    problems (missing keys / unexpected keys / shape mismatches). Empty list
    == a strict load will succeed."""
    ref_keys = set(reference_sd)
    cand_keys = set(candidate_sd)
    problems = []
    missing = sorted(ref_keys - cand_keys)
    unexpected = sorted(cand_keys - ref_keys)
    if missing:
        problems.append(f"missing keys ({len(missing)}): {missing[:12]}"
                        + (" ..." if len(missing) > 12 else ""))
    if unexpected:
        problems.append(f"unexpected keys ({len(unexpected)}): {unexpected[:12]}"
                        + (" ..." if len(unexpected) > 12 else ""))
    shape_mismatch = []
    for k in sorted(ref_keys & cand_keys):
        a, b = reference_sd[k], candidate_sd[k]
        if hasattr(a, "shape") and hasattr(b, "shape") and tuple(a.shape) != tuple(b.shape):
            shape_mismatch.append(f"{k}: checkpoint {tuple(b.shape)} vs model {tuple(a.shape)}")
    if shape_mismatch:
        problems.append(f"shape mismatches ({len(shape_mismatch)}): "
                        + "; ".join(shape_mismatch[:12])
                        + (" ..." if len(shape_mismatch) > 12 else ""))
    return problems


# ---------- core loader (backward-compatible signature extended) ----------

def load_state_compat(model, state, expect_state_dim=None, strict=True, ckpt_path=None):
    """Load a state_dict into `model` regardless of which side was compiled.

    expect_state_dim: if given, verify the model's first-Linear input dim
    against it BEFORE loading; on mismatch raise CheckpointCompatError stating
    expected vs got (+ ckpt_path when provided). Existing callers that pass
    only (model, state) keep working exactly as before.

    strict: forwarded to model.load_state_dict (default True, as before).
    A key/shape failure is re-raised as CheckpointCompatError with the full
    diff — never a raw torch error.
    """
    state = strip_orig_mod(state)
    if hasattr(model, "_orig_mod"):  # running under torch.compile
        state = add_orig_mod(state)

    if expect_state_dim is not None:
        in_dim = first_linear_in_features(model)
        if in_dim is not None and in_dim != int(expect_state_dim):
            where = f" (checkpoint: {ckpt_path})" if ckpt_path else ""
            raise CheckpointCompatError(
                f"Observation dimension mismatch{where}: model expects "
                f"state_dim={in_dim} but checkpoint declares "
                f"state_dim={int(expect_state_dim)}. The feature schema this "
                "checkpoint was trained on does not match this model/dataset "
                "(market_feature_count + portfolio_state_count). Rebuild the "
                "dataset or use a matching checkpoint.")

    import torch
    try:
        model.load_state_dict(state, strict=strict)
    except RuntimeError as e:  # key/shape failure -> informative diff
        problems = state_dict_problems(model.state_dict(), state)
        where = f" (checkpoint: {ckpt_path})" if ckpt_path else ""
        detail = "\n  ".join(problems) if problems else str(e)
        raise CheckpointCompatError(
            f"Checkpoint state_dict does not match the model{where}:\n  {detail}") from e
    return model


# ---------- metadata helpers (contract §5) ----------

def build_ckpt_metadata(feature_names, market_count, state_count, cfg,
                        xgb_artifact_id, arch_version):
    """Build the contract-§5 metadata block for a checkpoint.

    feature_names: ordered market-feature names (length must equal market_count)
    market_count:  number of MARKET feature columns per obs row
    state_count:   portfolio-state columns (must be 5: position, pnl,
                   drawdown, timefrac, frame)
    cfg:           trainer config — the arch-relevant subset is embedded so
                   the architecture can be reconstructed without guessing
    xgb_artifact_id: identity of the exact xgb artifact used to build features
    arch_version:  free-form arch tag (e.g. "v2-reviewer")
    """
    state_count = int(state_count)
    market_count = int(market_count)
    if state_count != PORTFOLIO_STATE_COUNT:
        raise CheckpointCompatError(
            f"portfolio_state_count must be {PORTFOLIO_STATE_COUNT}, got {state_count}")
    if feature_names is None:  # M5: tolerate the legacy no-names path
        raise CheckpointCompatError(
            "feature_names is required for contract-v2 checkpoint metadata "
            "(AssetDataset.feature_names provides them)")
    names = list(feature_names)
    if len(names) != market_count:
        raise CheckpointCompatError(
            f"feature_names length ({len(names)}) != market_count ({market_count})")
    meta = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": names,
        "market_feature_count": market_count,
        "portfolio_state_count": state_count,
        "state_dim": market_count + state_count,
        "arch_version": str(arch_version),
        "xgb_artifact_id": xgb_artifact_id,
    }
    if isinstance(cfg, dict):
        meta["arch_config"] = {k: cfg[k] for k in
                               ("encoder_size", "hidden_size", "num_gru_layers",
                                "review_size", "window") if k in cfg}
    return meta


def validate_ckpt_metadata(ck, model=None):
    """Validate the contract-§5 metadata block inside a loaded checkpoint.

    Returns a list of human-readable problems (EMPTY list == ok) so callers
    decide warn-vs-raise themselves. Checks key presence, internal
    consistency (state_dim == market + state, feature_names length, schema
    version) and, when `model` is given, that the declared state_dim matches
    the model's actual first-Linear input dim.
    """
    problems = []
    missing = [k for k in _METADATA_KEYS if k not in ck]
    if missing:
        problems.append(f"missing metadata keys {missing} — checkpoint "
                        "predates contract v2 or is corrupt")
        return problems  # nothing else can be cross-checked
    market_count = int(ck["market_feature_count"])
    state_count = int(ck["portfolio_state_count"])
    state_dim = int(ck["state_dim"])
    names = ck["feature_names"]
    if state_count != PORTFOLIO_STATE_COUNT:
        problems.append(
            f"portfolio_state_count must be {PORTFOLIO_STATE_COUNT}, got {state_count}")
    if state_dim != market_count + state_count:
        problems.append(
            f"state_dim={state_dim} inconsistent with market_feature_count="
            f"{market_count} + portfolio_state_count={state_count}")
    if not isinstance(names, (list, tuple)) or len(names) != market_count:
        got = len(names) if isinstance(names, (list, tuple)) else type(names).__name__
        problems.append(
            f"feature_names length ({got}) != market_feature_count ({market_count})")
    if int(ck["feature_schema_version"]) != FEATURE_SCHEMA_VERSION:
        problems.append(
            f"feature_schema_version={ck['feature_schema_version']} not supported "
            f"(expected {FEATURE_SCHEMA_VERSION})")
    if model is not None:
        in_dim = first_linear_in_features(model)
        if in_dim is not None and in_dim != state_dim:
            problems.append(
                f"state_dim={state_dim} but the model's first Linear consumes "
                f"{in_dim} inputs — this checkpoint was trained on a different "
                "feature schema")
    return problems


# ---------- checkpoint inventory (no model needed) ----------

def inspect_checkpoint(path, map_location="cpu"):
    """Full metadata inventory of a checkpoint file WITHOUT building a model.

    Returns a plain dict (JSON-safe):
      path, size_bytes, update, arch_version, arch_config,
      feature_schema_version, feature_names_count, state_dim,
      has_optimizer, optimizer (param_groups summary + n state entries),
      xgb_artifact_id, loadable (bool), load_error (str, when not loadable).

    "loadable" here = the file parses with torch.load and carries a
    'model' state_dict. NOTE: it does NOT verify the weights against a
    target architecture — use load_checkpoint() for that.
    """
    import os
    import torch
    info = {"path": str(path), "size_bytes": None, "update": None,
            "arch_version": None, "arch_config": None,
            "feature_schema_version": None, "feature_names_count": None,
            "state_dim": None, "has_optimizer": False, "optimizer": None,
            "xgb_artifact_id": None, "loadable": False, "load_error": None}
    try:
        info["size_bytes"] = int(os.path.getsize(path))
    except OSError as e:
        info["load_error"] = f"cannot stat file: {e}"
        return info
    try:
        ck = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as e:  # any unpickle / corruption -> report, don't raise
        info["load_error"] = f"torch.load failed: {type(e).__name__}: {e}"
        return info
    if not isinstance(ck, dict) or not isinstance(ck.get("model", ck.get("state_dict")), dict):
        info["load_error"] = ("file loaded but is not a checkpoint dict with a "
                              "'model' state_dict")
        return info
    info["loadable"] = True

    info["update"] = ck.get("update")
    info["arch_version"] = ck.get("arch_version")
    info["arch_config"] = ck.get("arch_config")
    info["feature_schema_version"] = ck.get("feature_schema_version")
    names = ck.get("feature_names")
    if isinstance(names, (list, tuple)):
        info["feature_names_count"] = len(names)
    info["state_dim"] = ck.get("state_dim")
    info["xgb_artifact_id"] = ck.get("xgb_artifact_id")

    opt = ck.get("optimizer")
    if isinstance(opt, dict):
        info["has_optimizer"] = True
        groups = []
        for g in opt.get("param_groups", []):
            groups.append({
                "lr": g.get("lr"),
                "betas": list(g["betas"]) if isinstance(g.get("betas"), (list, tuple)) else g.get("betas"),
                "weight_decay": g.get("weight_decay"),
                "n_params": len(g.get("params", [])),
            })
        info["optimizer"] = {
            "param_groups": groups,
            "n_state_entries": len(opt.get("state", {})),
        }
    return info


def _print_inventory(infos):
    """Human-readable table for a list of inspect_checkpoint results."""
    cols = [("path", 30), ("update", 7), ("arch", 12), ("schema", 7),
            ("names", 6), ("state_dim", 9), ("opt", 4), ("states", 7),
            ("xgb_id", 12), ("loadable", 8), ("size_MB", 8)]
    print(" | ".join(c.ljust(w) for c, w in cols))
    print("-+-".join("-" * w for _, w in cols))
    for inf in infos:
        opt = inf.get("optimizer") or {}
        lr = None
        wds = set()
        for g in opt.get("param_groups", []):
            if lr is None:
                lr = g.get("lr")
            wds.add(g.get("weight_decay"))
        xid = inf.get("xgb_artifact_id") or ""
        print(" | ".join([
            str(inf["path"]).ljust(30),
            str(inf.get("update")).ljust(7),
            str(inf.get("arch_version")).ljust(12),
            str(inf.get("feature_schema_version")).ljust(7),
            str(inf.get("feature_names_count")).ljust(6),
            str(inf.get("state_dim")).ljust(9),
            ("Y" if inf.get("has_optimizer") else "n").ljust(4),
            str(opt.get("n_state_entries", "")).ljust(7),
            (xid[:10] + "…" if len(xid) > 11 else xid).ljust(12),
            ("OK" if inf.get("loadable") else "FAIL").ljust(8),
            (f"{inf.get('size_bytes', 0) / 1e6:.1f}" if inf.get("size_bytes") else "").ljust(8),
        ]))


# ---------- full-file loader ----------

def load_checkpoint(model, path, map_location="cpu", weights_only=False,
                    strict=False, expect_state_dim=None):
    """torch.load a checkpoint file AND load its model weights into `model`.
    Returns the raw checkpoint dict (update/best_val/config/... metadata
    still accessible to the caller).

    Metadata validation (contract §5): if the checkpoint carries
    feature_names/state_dim metadata, it is validated against the model's
    actual first-Linear input dim. Default behavior on mismatch: load
    proceeds and a WARNING is emitted (a dimension-mismatched load itself
    still raises CheckpointCompatError via load_state_compat). strict=True
    turns the metadata mismatch into a CheckpointCompatError instead.
    """
    import warnings
    import torch
    ck = torch.load(path, map_location=map_location, weights_only=weights_only)

    declared = expect_state_dim
    if declared is None and isinstance(ck, dict):
        declared = ck.get("state_dim")

    try:
        load_state_compat(model, ck["model"], expect_state_dim=declared,
                          ckpt_path=str(path))
    except CheckpointCompatError as e:
        if strict:
            raise
        # A dimension mismatch is PHYSICALLY unloadable (torch cannot copy a
        # [256, 100] weight into a [256, 99] Linear), so the only non-raising
        # behavior is: warn loudly and skip the weight load. Callers get the
        # metadata back and a model whose weights were NOT replaced.
        warnings.warn(
            f"checkpoint {path}: {e} Weights were NOT loaded "
            "(strict=False); pass strict=True to make this an error.",
            stacklevel=2)
        return ck

    if isinstance(ck, dict) and "feature_names" in ck and "state_dim" in ck:
        problems = validate_ckpt_metadata(ck, model=model)
        if problems:
            msg = (f"checkpoint {path}: metadata problems — "
                   + "; ".join(problems))
            if strict:
                raise CheckpointCompatError(msg)
            warnings.warn(msg, stacklevel=2)
    return ck


def main():
    """CLI: python -m src.model.ckpt inspect models/latest.pt [more paths...]"""
    import argparse
    p = argparse.ArgumentParser(description="Checkpoint inventory (no model build)")
    p.add_argument("cmd", choices=["inspect"], help="subcommand")
    p.add_argument("paths", nargs="+", help="checkpoint files to inspect")
    p.add_argument("--json", action="store_true", help="emit raw JSON")
    a = p.parse_args()
    infos = [inspect_checkpoint(p) for p in a.paths]
    if a.json:
        import json
        print(json.dumps(infos, indent=1, default=str))
    else:
        _print_inventory(infos)


if __name__ == "__main__":
    main()
