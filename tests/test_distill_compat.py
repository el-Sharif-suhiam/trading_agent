"""Agent C tests: distillation obs mapping + checkpoint metadata (contract
v2 §5/§6).

Covers:
  - build_teacher_obs concat mapping (94+5=99 student -> 92+5=97 teacher),
    with the frame flag (LAST column) preserved at teacher position 96.
  - the pathological legacy case: student width 100 (95+5 old schema) ->
    teacher 97 — the old prefix-slice code misaligned the frame flag here;
    the concat mapping provably does not.
  - strict teacher reconstruction: tampered checkpoints fail with an
    informative CheckpointCompatError, never a raw torch error.
  - distill() smoke run on a tiny synthetic processed dir producing a
    loadable student checkpoint with embedded §5 metadata.
  - build/validate_ckpt_metadata roundtrip + tamper detection.
  - load_state_compat with/without expect_state_dim (legacy callers).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.distill import (build_teacher_obs, distill, sample_batch,
                         teacher_state_dim_from_ckpt, v2_agent)
from src.dataset import AssetDataset
from src.model import TradingAgent
from src.model.ckpt import (CheckpointCompatError, build_ckpt_metadata,
                            load_checkpoint, load_state_compat,
                            strip_orig_mod, validate_ckpt_metadata)

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

STUDENT_MARKET = 94     # schema v2
TEACHER_MARKET = 92     # legacy
STATE = 5
W = 96                  # minimum fine window build_teacher_obs accepts


def _tiny_cfg(tmp_path, **over):
    cfg = {
        "processed_dir": str(tmp_path / "processed"),
        "window": W,
        "encoder_size": 32, "hidden_size": 32, "num_gru_layers": 1,
        "review_size": 32,
        "seed": 42,
        "xgb_artifact_id": "test-artifact-id",
    }
    cfg.update(over)
    return cfg


def _make_processed_dir(processed_dir, n_assets=2, n_rows=3000,
                        market_count=STUDENT_MARKET, seed=7):
    """Mimic dataset.py's processed output: scaled CSVs (datetime, close,
    feature cols...) + train_manifest.csv + feature_schema.json."""
    os.makedirs(processed_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = ([f"f{i:03d}" for i in range(market_count - 2)]
             + ["xgb_dir_24", "xgb_vol_24"])
    rows = []
    for a in range(n_assets):
        close = 100 * np.exp(np.cumsum(rng.normal(0, .01, n_rows)))
        feats = rng.normal(size=(n_rows, market_count)).astype(np.float32)
        df = pd.DataFrame(feats, columns=names)
        df.insert(0, "close", close)
        t0 = pd.Timestamp("2025-01-01", tz="UTC")
        df.insert(0, "datetime",
                  pd.date_range(t0, periods=n_rows, freq="h").astype(str))
        name = f"A{a}_USDT_features.csv"
        df.to_csv(os.path.join(processed_dir, name), index=False)
        rows.append({"symbol": f"A{a}/USDT", "file": name,
                     "start_idx": 0, "end_idx": n_rows, "xgb_valid_idx": 0})
    pd.DataFrame(rows).to_csv(
        os.path.join(processed_dir, "train_manifest.csv"), index=False)
    schema = {
        "schema_version": 2, "feature_names": names,
        "market_feature_count": market_count,
        "portfolio_state_count": STATE,
        "state_dim": market_count + STATE,
        "xgb": {"features": ["xgb_dir_24", "xgb_vol_24"], "horizon": 24,
                "artifact": "xgb_global.joblib", "artifact_id": "test-artifact-id"},
    }
    with open(os.path.join(processed_dir, "feature_schema.json"), "w") as fh:
        json.dump(schema, fh)
    return names


def _make_teacher_ckpt(path, market_count=TEACHER_MARKET, cfg=None,
                       tamper=None, prefix=False):
    """A legacy teacher checkpoint: v2 arch, state_dim declared, own config."""
    tcfg = cfg or {"encoder_size": 32, "hidden_size": 32, "num_gru_layers": 1}
    torch.manual_seed(0)
    teacher = v2_agent(market_count, tcfg)
    sd = teacher.state_dict()
    if tamper == "drop_key":
        sd = {k: v for k, v in sd.items() if k != "gru.weight_ih_l0"}
    elif tamper == "wrong_shape":
        sd = dict(sd)
        sd["encoder.0.weight"] = torch.zeros(31, market_count + STATE)
    if prefix:
        sd = {f"_orig_mod.{k}": v for k, v in sd.items()}
    ck = {"model": sd, "update": 123, "state_dim": market_count + STATE,
          "config": dict(tcfg), "best_val": 0.1}
    torch.save(ck, path)
    return ck


# ---------------------------------------------------------------------------
# 1. mapping: student [B,T,W,99] (94+5) -> teacher [B,T,W+32,97]
# ---------------------------------------------------------------------------

def test_teacher_obs_mapping_99_to_97():
    torch.manual_seed(3)
    B, T = 2, 3
    x = torch.randn(B, T, W, STUDENT_MARKET + STATE)
    # make the state cols realistic: neutral portfolio state, frame flag 0
    x[..., -STATE:] = 0.0
    out = build_teacher_obs(x, teacher_state_dim=TEACHER_MARKET + STATE)
    n_coarse = 24 + 8
    assert out.shape == (B, T, W + n_coarse, TEACHER_MARKET + STATE)

    fine = out[:, :, :W]                       # fine rows pass through
    assert torch.equal(fine[..., :TEACHER_MARKET], x[..., :TEACHER_MARKET])
    # state cols: teacher 92:97 == student LAST 5 (94:99)
    assert torch.equal(fine[..., TEACHER_MARKET:], x[..., -STATE:])
    # frame flag: teacher position 96 == student position 98 (last col)
    assert torch.equal(fine[..., 96], x[..., 98])
    assert torch.all(fine[..., 96] == 0.0)     # student rows are fine
    # coarse rows: means of the fine rows they aggregate, frame flag == 1
    c4 = out[:, :, W:W + 24]
    expect4 = x[:, :, -96:].reshape(B, T, 24, 4, -1).mean(dim=3)
    assert torch.allclose(c4[..., :TEACHER_MARKET], expect4[..., :TEACHER_MARKET])
    assert torch.all(c4[..., 96] == 1.0)
    c12 = out[:, :, W + 24:]
    expect12 = x[:, :, -96:].reshape(B, T, 8, 12, -1).mean(dim=3)
    assert torch.allclose(c12[..., :TEACHER_MARKET], expect12[..., :TEACHER_MARKET])
    assert torch.all(c12[..., 96] == 1.0)


# ---------------------------------------------------------------------------
# 2. pathological legacy case: student width 100 (95+5 OLD schema)
# ---------------------------------------------------------------------------

def test_teacher_obs_mapping_width_100_legacy_schema():
    """Old 95-market schema: student row = [95 market | 5 state] = 100 cols.
    The OLD prefix slice x[..., :97] would keep 95 market + only 2 state
    cols (position, pnl) — dropping drawdown/time AND putting a market
    column at frame position 96, corrupting fine/coarse splitting. The
    concat mapping must handle it correctly."""
    torch.manual_seed(4)
    B, T = 2, 2
    x = torch.randn(B, T, W, 95 + STATE)
    # realistic state: [pos=0, pnl=1, dd=2, tf=3, frame=0]
    x[..., -STATE:] = torch.tensor([0.0, 1.0, 2.0, 3.0, 0.0])
    out = build_teacher_obs(x, teacher_state_dim=TEACHER_MARKET + STATE)
    assert out.shape == (B, T, W + 32, TEACHER_MARKET + STATE)
    assert torch.equal(out[:, :, :W][..., :TEACHER_MARKET], x[..., :TEACHER_MARKET])
    assert torch.equal(out[:, :, :W][..., TEACHER_MARKET:], x[..., -STATE:])
    assert torch.equal(out[:, :, :W][..., 96], x[..., 99])   # frame preserved
    assert torch.all(out[:, :, :W][..., 96] == 0.0)
    # prove the OLD code was wrong here: prefix slice puts student col 96
    # (pnl=1, a state col — NOT the frame flag) at teacher position 96
    old = x[..., :TEACHER_MARKET + STATE]
    assert not torch.equal(old[..., 96], x[..., 99])

    # and a student too narrow to carry 5 state cols after the teacher's
    # market slice fails fast instead of silently misaligning
    with pytest.raises(CheckpointCompatError, match="state columns"):
        build_teacher_obs(torch.randn(B, T, W, 96), TEACHER_MARKET + STATE)


# ---------------------------------------------------------------------------
# 3. strict teacher reconstruction
# ---------------------------------------------------------------------------

def test_teacher_state_dim_metadata_weight_disagreement(tmp_path):
    ck = _make_teacher_ckpt(tmp_path / "t.pt")          # weights imply 97
    ck["state_dim"] = 99                                 # declared lies
    torch.save(ck, tmp_path / "t2.pt")
    with pytest.raises(CheckpointCompatError, match="inconsistent"):
        teacher_state_dim_from_ckpt(torch.load(tmp_path / "t2.pt",
                                               weights_only=False))


def test_teacher_strict_rejects_dropped_key(tmp_path):
    p = tmp_path / "t.pt"
    _make_teacher_ckpt(p, tamper="drop_key")
    cfg = _tiny_cfg(tmp_path)
    with pytest.raises(CheckpointCompatError, match="missing keys.*gru"):
        distill(str(p), str(tmp_path / "out.pt"), cfg, torch.device("cpu"),
                epochs=1, batches=1, batch=2, seq_len=4)


def test_teacher_strict_rejects_wrong_shape(tmp_path):
    p = tmp_path / "t.pt"
    _make_teacher_ckpt(p, tamper="wrong_shape")
    cfg = _tiny_cfg(tmp_path)
    with pytest.raises(CheckpointCompatError, match="shape mismatches"):
        distill(str(p), str(tmp_path / "out.pt"), cfg, torch.device("cpu"),
                epochs=1, batches=1, batch=2, seq_len=4)


def test_teacher_accepts_compiled_prefix(tmp_path):
    p = tmp_path / "t.pt"
    _make_teacher_ckpt(p, prefix=True)
    torch.load(p, weights_only=False)["model"]  # sanity: saved with prefix
    cfg = _tiny_cfg(tmp_path)
    _make_processed_dir(cfg["processed_dir"])
    out = tmp_path / "out.pt"
    distill(str(p), str(out), cfg, torch.device("cpu"),
            epochs=1, batches=1, batch=2, seq_len=4)
    assert out.exists()


# ---------------------------------------------------------------------------
# 4. distill smoke: tiny synthetic dataset -> loadable student + metadata
# ---------------------------------------------------------------------------

def test_distill_smoke_produces_metadata_checkpoint(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    names = _make_processed_dir(cfg["processed_dir"], n_assets=2, n_rows=3000)
    assert len(names) == STUDENT_MARKET
    teacher_p = tmp_path / "teacher.pt"
    _make_teacher_ckpt(teacher_p)

    out = tmp_path / "student.pt"
    distill(str(teacher_p), str(out), cfg, torch.device("cpu"),
            epochs=1, batches=2, batch=2, seq_len=4, lr=1e-3)

    ck = torch.load(out, weights_only=False)
    # contract §5 metadata embedded (top-level keys)
    assert ck["feature_schema_version"] == 2
    assert ck["feature_names"] == names
    assert ck["market_feature_count"] == STUDENT_MARKET
    assert ck["portfolio_state_count"] == STATE
    assert ck["state_dim"] == STUDENT_MARKET + STATE
    assert ck["xgb_artifact_id"] == "test-artifact-id"
    assert "arch_version" in ck

    # loadable through the standard loader into a matching student arch
    student = TradingAgent(STUDENT_MARKET + STATE, encoder_size=32,
                           hidden_size=32, num_gru_layers=1, review_size=32)
    load_checkpoint(student, out, weights_only=False, strict=True)
    ref = strip_orig_mod(ck["model"])
    for k, v in ref.items():
        assert torch.equal(student.state_dict()[k], v)

    # student runs a forward pass on dataset-shaped obs
    ds = AssetDataset(cfg["processed_dir"], "train", cfg["window"])
    win = sample_batch(ds, np.random.default_rng(0), 2, 4, cfg["window"])
    assert win.shape == (2, 4, cfg["window"], STUDENT_MARKET + STATE)
    assert np.all(win[..., -1] == 0.0)          # frame flag explicit 0
    d, v, _ = student.forward_sequence(torch.from_numpy(win))
    assert d.mean.shape == (2, 4)


# ---------------------------------------------------------------------------
# 5. metadata roundtrip + tamper detection
# ---------------------------------------------------------------------------

def test_metadata_roundtrip_and_tamper():
    names = [f"f{i}" for i in range(STUDENT_MARKET)]
    meta = build_ckpt_metadata(names, STUDENT_MARKET, STATE,
                               {"encoder_size": 32, "hidden_size": 32,
                                "num_gru_layers": 1, "window": 96},
                               "artifact-sha1", "v3-distilled")
    ck = {"model": {}, **meta}
    assert validate_ckpt_metadata(ck) == []
    assert validate_ckpt_metadata(ck, model=TradingAgent(
        STUDENT_MARKET + STATE, 8, 8, 1, review_size=8)) == []

    bad = dict(ck, state_dim=100)                # tampered
    probs = validate_ckpt_metadata(bad, model=TradingAgent(
        STUDENT_MARKET + STATE, 8, 8, 1, review_size=8))
    assert any("state_dim" in p for p in probs)

    for key in ("feature_names", "market_feature_count", "arch_version"):
        stripped = {k: v for k, v in ck.items() if k != key}
        assert validate_ckpt_metadata(stripped), f"{key} absence undetected"

    bad_names = dict(ck, feature_names=names[:93])
    assert validate_ckpt_metadata(bad_names)

    with pytest.raises(CheckpointCompatError, match="portfolio_state_count"):
        build_ckpt_metadata(names, STUDENT_MARKET, 4, {}, "a", "v")
    with pytest.raises(CheckpointCompatError, match="feature_names length"):
        build_ckpt_metadata(names[:5], STUDENT_MARKET, STATE, {}, "a", "v")


# ---------------------------------------------------------------------------
# 6. load_state_compat: expect_state_dim strictness + legacy callers
# ---------------------------------------------------------------------------

def test_load_state_compat_expect_state_dim_mismatch_raises():
    model = TradingAgent(STUDENT_MARKET + STATE, 8, 8, 1, review_size=8)
    other = TradingAgent(STUDENT_MARKET + 1 + STATE, 8, 8, 1, review_size=8)
    with pytest.raises(CheckpointCompatError, match="state_dim=99.*100|100.*99"):
        load_state_compat(model, other.state_dict(), expect_state_dim=100,
                          ckpt_path="/fake/ckpt.pt")


def test_load_state_compat_legacy_callers_still_work():
    model = TradingAgent(STUDENT_MARKET + STATE, 8, 8, 1, review_size=8)
    # old signature (model, state) — no strictness — still loads fine
    load_state_compat(model, model.state_dict())
    compiled = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    load_state_compat(model, compiled)
    # shape mismatch (physically unloadable) -> informative error even
    # without expect_state_dim
    other = TradingAgent(STUDENT_MARKET + 1 + STATE, 8, 8, 1, review_size=8)
    with pytest.raises(CheckpointCompatError, match="shape mismatches"):
        load_state_compat(model, other.state_dict())


def test_load_checkpoint_warns_by_default_raises_in_strict(tmp_path):
    p = tmp_path / "ck.pt"
    names = [f"f{i}" for i in range(STUDENT_MARKET)]
    meta = build_ckpt_metadata(names, STUDENT_MARKET, STATE, {}, "a", "v")
    model_ok = TradingAgent(STUDENT_MARKET + STATE, 8, 8, 1, review_size=8)
    torch.save({"model": model_ok.state_dict(), **meta}, p)

    bigger = TradingAgent(STUDENT_MARKET + 1 + STATE, 8, 8, 1, review_size=8)
    # dimension mismatch is caught by load_state_compat (declared state_dim
    # 99 vs a 100-input model): warns by default, weights NOT loaded
    with pytest.warns(UserWarning, match="dimension mismatch"):
        ck = load_checkpoint(bigger, p, weights_only=False)
    assert "state_dim" in ck                      # metadata still returned

    with pytest.raises(CheckpointCompatError, match="dimension mismatch"):
        load_checkpoint(bigger, p, weights_only=False, strict=True)

    # a metadata-only inconsistency (weights still match) warns via
    # validate_ckpt_metadata instead: 93 names vs market_feature_count=94
    tampered = dict(torch.load(p, weights_only=False))
    tampered["feature_names"] = names[:STUDENT_MARKET - 1]
    p2 = tmp_path / "ck2.pt"
    torch.save(tampered, p2)
    with pytest.warns(UserWarning, match="metadata problems"):
        load_checkpoint(model_ok, p2, weights_only=False)
    with pytest.raises(CheckpointCompatError, match="metadata problems"):
        load_checkpoint(model_ok, p2, weights_only=False, strict=True)

    # matching model: no warning, weights loaded
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        load_checkpoint(model_ok, p, weights_only=False)
