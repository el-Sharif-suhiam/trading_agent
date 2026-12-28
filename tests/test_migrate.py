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
                               legacy_market_names, migrate_checkpoint,
                               resolve_reset_indices)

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


# ---- ablation variant B: --reset-feature (xgb_vol_24 stale-meaning fix) ----

def _migrate_both(tmp, reset=None):
    """Variant A (reset=None) vs variant B (reset given) from the same
    source; returns (ck_a, ck_b, report_b)."""
    ck, _ = _legacy_state()
    src = os.path.join(tmp, "legacy.pt")
    torch.save(ck, src)
    outs = []
    for tag, r in (("a", None), ("b", reset)):
        out = os.path.join(tmp, f"out_{tag}.pt")
        migrate_checkpoint(src, out, NEW_MARKET, SMALL_CFG,
                           old_processed=None, xgb_artifact_id="testsha1",
                           reset_features=r)
        outs.append(torch.load(out, map_location="cpu", weights_only=False))
    return outs[0], outs[1]


def test_reset_only_named_tensor_differs():
    """Variant A vs B: ONLY encoder.0.weight (and its optimizer momentum)
    may differ — every other tensor bit-identical."""
    with tempfile.TemporaryDirectory() as td:
        ck_a, ck_b = _migrate_both(td, reset=["xgb_vol_24"])
        # model tensors: all identical except the sliced encoder input
        for k in ck_a["model"]:
            a, b = ck_a["model"][k], ck_b["model"][k]
            if k == "encoder.0.weight":
                assert not torch.equal(a, b)
            else:
                assert torch.equal(a, b), f"variant B touched {k}"
        # optimizer tensors identical except the encoder's momentum pair
        i_enc = [i for i, e in ck_a["optimizer"]["state"].items()
                 if e["exp_avg"].shape == (32, 99)][0]
        assert set(ck_a["optimizer"]["state"]) == set(ck_b["optimizer"]["state"])
        for pidx in ck_a["optimizer"]["state"]:
            for key in ("exp_avg", "exp_avg_sq"):
                a = ck_a["optimizer"]["state"][pidx].get(key)
                b = ck_b["optimizer"]["state"][pidx].get(key)
                if a is None and b is None:
                    continue
                if pidx == i_enc:
                    assert not torch.equal(a, b), key
                else:
                    assert torch.equal(a, b), f"opt momentum {pidx}.{key}"


def test_reset_zeroes_weights_and_momentum_at_name_indices():
    with tempfile.TemporaryDirectory() as td:
        ck_a, ck_b = _migrate_both(td, reset=["xgb_vol_24"])
        vol_idx = NEW_MARKET.index("xgb_vol_24")          # 93, by NAME
        dir_idx = NEW_MARKET.index("xgb_dir_24")          # 92 — must survive
        W = ck_b["model"]["encoder.0.weight"]
        assert bool((W[:, vol_idx] == 0.0).all())
        assert bool((W[:, dir_idx] != 0.0).any())         # neighbor untouched
        assert torch.equal(W[:, dir_idx], ck_a["model"]["encoder.0.weight"][:, dir_idx])
        # bias untouched
        assert torch.equal(ck_a["model"]["encoder.0.bias"],
                           ck_b["model"]["encoder.0.bias"])
        # momentum zeroed EXACTLY at the same indices, elsewhere == variant A
        i_enc = [i for i, e in ck_a["optimizer"]["state"].items()
                 if e["exp_avg"].shape == (32, 99)][0]
        for key in ("exp_avg", "exp_avg_sq"):
            m_a = ck_a["optimizer"]["state"][i_enc][key]
            m_b = ck_b["optimizer"]["state"][i_enc][key]
            assert bool((m_b[:, vol_idx] == 0.0).all()), key
            mask = torch.ones(99, dtype=torch.bool); mask[vol_idx] = False
            assert torch.equal(m_b[:, mask], m_a[:, mask]), key
        # momentum was non-zero at that column BEFORE the reset (7.0 sentinel)
        assert bool((m_a[:, vol_idx] != 0.0).all()), \
            "test invalid: sentinel momentum must be non-zero pre-reset"


def test_reset_lookup_by_name_not_position():
    """xgb_vol_24 sits at index 93; xgb_dir_24 at 92. Resetting by name must
    hit 93 (and never 92) even though both are xgb columns."""
    assert NEW_MARKET.index("xgb_vol_24") == 93
    assert NEW_MARKET.index("xgb_dir_24") == 92
    assert resolve_reset_indices(NEW_MARKET, ["xgb_vol_24"]) == [93]
    assert resolve_reset_indices(NEW_MARKET, ["xgb_vol_24", "xgb_dir_24"]) == [92, 93]
    # a feature at the same position under a different name must NOT resolve
    shuffled = list(NEW_MARKET)
    shuffled[93] = "imposter_93"
    with pytest.raises(CheckpointCompatError, match="not found in the new feature_names"):
        resolve_reset_indices(shuffled, ["xgb_vol_24"])


def test_reset_rejects_base_and_state_columns():
    with tempfile.TemporaryDirectory() as td:
        ck, _ = _legacy_state()
        src = os.path.join(td, "legacy.pt")
        torch.save(ck, src)
        out = os.path.join(td, "out.pt")
        for bad in (NEW_MARKET[0], "position", "pnl", "frame", "unknown_feat"):
            with pytest.raises(CheckpointCompatError, match="not a v2 xgb feature"):
                migrate_checkpoint(src, out, NEW_MARKET, SMALL_CFG,
                                   old_processed=None, reset_features=[bad])
        assert not os.path.exists(out)  # nothing written on rejection
