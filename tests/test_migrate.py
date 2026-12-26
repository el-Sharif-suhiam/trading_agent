"""Checkpoint migration tests (contract v2 §5/§6): legacy 100-col -> v2 99-col.

Proves the name-based correspondence, the explicit single dropped column
(xgb_edge), the rename (xgb_vol_24 <- xgb_vol), loud failures on missing
sources / width mismatch, metadata stamping, dry-run, and the REAL
checkpoints (models/latest.pt etc.).
"""
import json
import os
import tempfile

import pytest
import torch

from src.model.agent import TradingAgent
from src.model.ckpt import CheckpointCompatError, load_checkpoint
from src.model.migrate import (LEGACY_STATE_NAMES, LEGACY_XGB_TAIL,
                               XGB_RENAME, build_column_map,
                               legacy_market_names, migrate_checkpoint)

BASE = [f"base_{i}" for i in range(92)]
NEW_MARKET = BASE + ["xgb_dir_24", "xgb_vol_24"]
LEGACY_MARKET = BASE + LEGACY_XGB_TAIL          # verified old header order
SMALL_CFG = {"encoder_size": 32, "hidden_size": 32,
             "num_gru_layers": 1, "window": 160}


def _legacy_state(old_dim=100, encoder_size=32, hidden_size=32, layers=1):
    """Synthetic legacy checkpoint: real TradingAgent at old width, with
    encoder input columns set to UNIQUE sentinel values (col j -> j+1) so
    the column correspondence is directly checkable."""
    m = TradingAgent(old_dim, encoder_size, hidden_size, layers)
    W = m.encoder[0].weight
    W.data[:] = torch.arange(W.shape[1], dtype=W.dtype).unsqueeze(0) + 1.0
    # Adam state mimicking the trainer: momentum saved at the OLD param
    # shapes (encoder.0 at old width) — the migration must slice it
    state = {}
    for i, (n, p) in enumerate(m.named_parameters()):
        if n == "encoder.0.weight":
            state[i] = {"step": torch.tensor(1),
                        "exp_avg": torch.full_like(p, 7.0),
                        "exp_avg_sq": torch.full_like(p, 3.0)}
        else:
            state[i] = {"step": torch.tensor(1),
                        "exp_avg": torch.zeros_like(p),
                        "exp_avg_sq": torch.zeros_like(p)}
    ck = {"model": m.state_dict(), "update": 123, "feature_count": old_dim - 5,
          "config": SMALL_CFG,
          "optimizer": {"param_groups": [{"lr": 1e-3, "params": list(state)}],
                        "state": state}}
    return ck, m


def test_column_map_name_based():
    idx, dropped = build_column_map(LEGACY_MARKET, NEW_MARKET)
    assert len(idx) == 99
    assert dropped == ["xgb_edge"]                      # the ONLY drop, named
    # base columns map 1:1; dir maps 1:1; vol_24 <- vol (rename); state 1:1
    assert idx[:92] == list(range(92))
    assert idx[92] == LEGACY_MARKET.index("xgb_dir_24")
    assert idx[93] == LEGACY_MARKET.index("xgb_vol")    # rename applied
    # state cols sit after the 95 legacy market cols in old obs
    assert idx[94:] == [len(LEGACY_MARKET) + LEGACY_STATE_NAMES.index(n)
                        for n in LEGACY_STATE_NAMES]
    assert idx[94:] == list(range(95, 100))


def test_missing_source_raises():
    with pytest.raises(CheckpointCompatError, match="no legacy source"):
        build_column_map(LEGACY_MARKET, BASE + ["xgb_dir_24", "xgb_bravo"])


def test_legacy_market_names_fallback():
    names = legacy_market_names(NEW_MARKET, old_processed=None)
    assert names == LEGACY_MARKET
    assert len(names) == 95


def test_migrate_roundtrip_strict_load_and_sentinels():
    ck, old_model = _legacy_state()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "latest_v2.pt")
        # write the synthetic ckpt to disk (migrate_checkpoint takes a path)
        ck_path = os.path.join(td, "legacy.pt")
        torch.save(ck, ck_path)
        rep = migrate_checkpoint(ck_path, out, NEW_MARKET, SMALL_CFG,
                                 old_processed=None, xgb_artifact_id="testsha1")
        assert rep["old_dim"] == 100 and rep["new_dim"] == 99
        assert rep["dropped_legacy_cols"] == ["xgb_edge"]
        assert rep["update"] == 123

        ck2 = torch.load(out, map_location="cpu", weights_only=False)
        W_old = ck["model"]["encoder.0.weight"]
        W_new = ck2["model"]["encoder.0.weight"]
        assert W_new.shape == (32, 99)
        idx, _ = build_column_map(LEGACY_MARKET, NEW_MARKET)
        # sentinel correspondence: new col j carries old col src(j) values
        for j in range(99):
            assert torch.equal(W_new[:, j], W_old[:, idx[j]]), f"col {j}"
        # every other layer copied verbatim
        for k in ck["model"]:
            if k != "encoder.0.weight":
                assert torch.equal(ck["model"][k], ck2["model"][k]), k
        # strict load into a fresh v2 model
        m = TradingAgent(99, 32, 32, 1)
        m.load_state_dict(ck2["model"], strict=True)
        # metadata stamped (contract §5)
        assert ck2["feature_schema_version"] == 2
        assert ck2["feature_names"] == NEW_MARKET
        assert ck2["state_dim"] == 99
        assert ck2["market_feature_count"] == 94
        assert ck2["xgb_artifact_id"] == "testsha1"
        assert ck2["feature_count"] == 94
        assert ck2["arch_config"]["encoder_size"] == 32

        # optimizer state migrated: sliced layer's momentum carries the SAME
        # idx and preserves values; everything else kept verbatim
        opt2 = ck2["optimizer"]
        names = [n for n, _ in m.named_parameters()]
        i_enc = names.index("encoder.0.weight")
        assert opt2["state"][i_enc]["exp_avg"].shape == (32, 99)
        assert bool((opt2["state"][i_enc]["exp_avg"] == 7.0).all())
        assert bool((opt2["state"][i_enc]["exp_avg_sq"] == 3.0).all())
        for i, (n, p) in enumerate(m.named_parameters()):
            if n != "encoder.0.weight":
                assert opt2["state"][i]["exp_avg"].shape == tuple(p.shape), n
                assert bool((opt2["state"][i]["exp_avg"] == 0.0).all()), n


def test_migrate_dry_run_no_write():
    ck, _ = _legacy_state()
    with tempfile.TemporaryDirectory() as td:
        ck_path = os.path.join(td, "legacy.pt")
        torch.save(ck, ck_path)
        out = os.path.join(td, "out.pt")
        rep = migrate_checkpoint(ck_path, out, NEW_MARKET, SMALL_CFG,
                                 old_processed=None, dry_run=True)
        assert rep["dry_run"] is True
        assert not os.path.exists(out)


def test_migrate_width_mismatch_raises():
    ck, _ = _legacy_state(old_dim=101)   # encoder input 101, market 96 != 95
    with tempfile.TemporaryDirectory() as td:
        ck_path = os.path.join(td, "legacy.pt")
        torch.save(ck, ck_path)
        with pytest.raises(CheckpointCompatError, match="legacy market width"):
            migrate_checkpoint(ck_path, os.path.join(td, "o.pt"),
                               NEW_MARKET, SMALL_CFG, old_processed=None)


def test_migrate_rename_map_consistency():
    assert XGB_RENAME == {"xgb_vol_24": "xgb_vol"}
    assert "xgb_vol" in LEGACY_MARKET and "xgb_vol_24" in NEW_MARKET
    assert "xgb_edge" not in NEW_MARKET and "xgb_edge" in LEGACY_MARKET


# ---- real checkpoints (the proof for the report) ----
REAL_CFG = json.load(open("config/default.json"))
SCHEMA = json.load(open("data/processed_v2/feature_schema.json"))


@pytest.mark.parametrize("name", ["latest", "best", "stable"])
def test_migrate_real_checkpoints(name):
    # after promotion the canonical models/<name>.pt is already v2-migrated;
    # the LEGACY source is the *_pre_v2 archive (fall back if absent)
    legacy = f"models/{name}_pre_v2.pt"
    src = legacy if os.path.exists(legacy) else f"models/{name}.pt"
    if not os.path.exists(src):
        pytest.skip(f"{src} absent")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, f"{name}_v2.pt")
        rep = migrate_checkpoint(src, out, SCHEMA["feature_names"], REAL_CFG,
                                 old_processed="data/processed",
                                 xgb_artifact_id=SCHEMA["xgb"]["artifact_id"])
        assert rep["old_dim"] == 100 and rep["new_dim"] == 99
        assert rep["dropped_legacy_cols"] == ["xgb_edge"]
        m = TradingAgent(99, REAL_CFG["encoder_size"], REAL_CFG["hidden_size"],
                         REAL_CFG["num_gru_layers"])
        ck2 = load_checkpoint(m, out, map_location="cpu",
                             weights_only=False, strict=True)
        assert ck2.get("feature_schema_version") == 2
        assert ck2.get("xgb_artifact_id") == SCHEMA["xgb"]["artifact_id"]
        assert ck2.get("update") == torch.load(src, map_location="cpu",
                                               weights_only=False).get("update")
        # optimizer state: sliced layer's momentum (256, 99), rest verbatim
        opt2 = ck2["optimizer"]
        assert opt2["state"][0]["exp_avg"].shape == (256, 99)
        assert opt2["state"][0]["exp_avg_sq"].shape == (256, 99)
        old_opt = torch.load(src, map_location="cpu",
                             weights_only=False)["optimizer"]
        for pidx, entry in opt2["state"].items():
            if pidx != 0:
                assert torch.equal(entry["exp_avg"],
                                   old_opt["state"][pidx]["exp_avg"]), pidx
