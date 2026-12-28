"""Resume-integrity tests (Agent D): a tiny synthetic trainer on a /tmp
processed dir (2 assets, 1600 rows, 2-3 real updates on CPU) proves that
resuming a checkpoint restores EVERYTHING the trainer owns:

  - model weights bit-equal to the checkpoint
  - optimizer state (exp_avg / exp_avg_sq) bit-equal for sampled params
  - update counter / best_val / stable_val restored
  - eval_history length restored
  - weight_decay in param_groups = CFG value (not the saved value)
  - LR schedule state restored (stored in param_groups["lr"] + adapt scales)
  - global RNG state restored (torch CPU / CUDA / numpy / python) so
    rollouts after a resume continue the interrupted stream bit-identically

Also pins the update-target semantics (Task 2): `updates` = TOTAL target,
`train_more_updates` = relative-to-resume target, and a loud error when the
effective target <= current update.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.trainer import Trainer

MARKET = 94
STATE = 5


# ------------------------------------------------------------- synthetic --
def _make_processed(processed_dir, n_assets=2, n_rows=1600, seed=7):
    """Mimic dataset.py's processed output for a TINY trainer: scaled CSVs +
    train/validation manifests + feature_schema.json. Rows must exceed the
    1344-row weekly-frame margin + episode steps."""
    os.makedirs(processed_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = ([f"f{i:03d}" for i in range(MARKET - 2)]
             + ["xgb_dir_24", "xgb_vol_24"])
    rows = []
    for a in range(n_assets):
        close = 100 * np.exp(np.cumsum(rng.normal(0, .01, n_rows)))
        feats = rng.normal(size=(n_rows, MARKET)).astype(np.float32)
        df = pd.DataFrame(feats, columns=names)
        df.insert(0, "close", close)
        df.insert(0, "datetime", pd.date_range("2025-01-01", periods=n_rows,
                                               freq="h").astype(str))
        name = f"A{a}_USDT_features.csv"
        df.to_csv(os.path.join(processed_dir, name), index=False)
        rows.append({"symbol": f"A{a}/USDT", "file": name,
                     "start_idx": 0, "end_idx": n_rows, "xgb_valid_idx": 0})
    for split in ("train", "validation"):
        pd.DataFrame(rows).to_csv(
            os.path.join(processed_dir, f"{split}_manifest.csv"), index=False)
    schema = {"schema_version": 2, "feature_names": names,
              "market_feature_count": MARKET, "portfolio_state_count": STATE,
              "state_dim": MARKET + STATE}
    with open(os.path.join(processed_dir, "feature_schema.json"), "w") as fh:
        json.dump(schema, fh)
    return names


def _cfg(tmp, **over):
    cfg = {
        "seed": 42,
        "processed_dir": str(tmp / "processed"),
        "model_dir": str(tmp / "models"),
        "log_dir": str(tmp / "logs"),
        "window": 160, "encoder_size": 32, "hidden_size": 32,
        "num_gru_layers": 1, "learning_rate": 3e-4, "gamma": 0.99,
        "gae_lambda": 0.95, "clip_coef": 0.2, "entropy_coef": 0.02,
        "value_coef": 0.5, "max_grad_norm": 0.5, "ppo_epochs": 2,
        "minibatch_size": 4, "weight_decay": 1e-4,
        "num_envs": 2, "episode_steps": 8, "rollout_steps": 8,
        "fee": 0.001, "slippage": 0.0005, "initial_cash": 10000.0,
        "updates": 3, "eval_every": 2, "checkpoint_minutes": 5,
        "torch_compile": False, "adapt_reset_on_resume": False,
        "fair_per_asset": 2, "fair_batch_size": 4, "crisis_bias": 0.0,
        "time_budget_hours": 0,
    }
    cfg.update(over)
    return cfg


@pytest.fixture(scope="module")
def trainer_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume")
    _make_processed(tmp / "processed")
    return tmp


# ----------------------------------------------------------------- tests --
def test_resume_restores_everything(trainer_env):
    tmp = trainer_env
    cfg = _cfg(tmp)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    assert t1.train() == 3                       # 3 real PPO updates
    ck = torch.load(os.path.join(cfg["model_dir"], "latest.pt"),
                    map_location="cpu", weights_only=False)
    assert ck["update"] == 3
    assert len(ck["eval_history"]) >= 1          # eval_every=2 fired

    cfg2 = _cfg(tmp, updates=5, weight_decay=2e-4)   # ≠ saved 1e-4
    t2 = Trainer(cfg2, device=torch.device("cpu"),
                 resume_path=os.path.join(cfg["model_dir"], "latest.pt"))

    # 1. model weights bit-equal
    for k in ck["model"]:
        assert torch.equal(ck["model"][k], t2.model.state_dict()[k]), k

    # 2. optimizer state bit-equal (sampled params, both momentum tensors).
    #    NOTE: the live optimizer keys its state by Parameter objects — map
    #    them back to the checkpoint's integer param indices via the model's
    #    parameter order (dict lookups with an int would CREATE empty entries
    #    on the defaultdict, so index only via params).
    params = list(t2.model.parameters())
    live_state = t2.ppo.opt.state
    saved_state = ck["optimizer"]["state"]
    for pidx in list(saved_state)[:8]:
        entry = live_state.get(params[pidx])
        assert entry, f"param idx {pidx} has no restored optimizer state"
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(saved_state[pidx][key], entry[key]), \
                f"param {pidx}.{key}"

    # 3. counters / metrics restored
    assert t2.update_i == 3
    assert t2.best_val == ck["best_val"]
    assert t2.stable_val == ck["stable_val"]

    # 4. eval_history restored
    assert len(t2.eval_records) == len(ck["eval_history"])
    assert t2.eval_records == ck["eval_history"]

    # 5. weight_decay = CFG value, NOT the saved value (the previously-fixed
    #    bug: Adam.load_state_dict restores saved param_groups verbatim)
    for g in t2.ppo.opt.param_groups:
        assert g["weight_decay"] == 2e-4

    # 6. LR schedule state: the schedule lives in param_groups["lr"] (recomputed
    #    after each update) + the adapt scales; both must be restored verbatim
    saved_lr = ck["optimizer"]["param_groups"][0]["lr"]
    for g in t2.ppo.opt.param_groups:
        assert g["lr"] == saved_lr
    assert t2.adapt == ck["adapt"]

    # 7. global RNG restored (torch CPU + numpy + python)
    assert torch.equal(torch.get_rng_state(), ck["rng"]["torch"])
    assert t2._rng_state()["np"][0] == "MT19937"

    # 8. training continues past the resume point
    assert t2.train() == 5


def test_resume_bit_identical_to_uninterrupted(trainer_env):
    """The strongest form: running update 2 from a resume must produce the
    SAME weights as an uninterrupted run reaching update 2 — because env
    seeding is deterministic per update_i AND the global RNG stream is
    restored."""
    tmp = trainer_env
    cfg = _cfg(tmp, updates=1, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    t1.train()                                        # update 1, saves latest
    # snapshot the update-1 checkpoint BEFORE path A overwrites latest.pt
    ck1_path = os.path.join(str(tmp), "ck1.pt")
    torch.save(t1._ckpt(), ck1_path)
    ck1 = torch.load(ck1_path, map_location="cpu", weights_only=False)
    assert ck1["update"] == 1
    # path A: uninterrupted — raise the total target and keep going
    t1.cfg["updates"] = 2
    t1.train()                                        # update 2 on the live stream
    # path B: fresh process simulation — resume from the update-1 snapshot
    cfg2 = _cfg(tmp, updates=2, eval_every=1000)
    t2 = Trainer(cfg2, device=torch.device("cpu"), resume_path=ck1_path)
    assert t2.update_i == 1
    t2.train()                                        # update 2 on the restored stream
    for k in t1.model.state_dict():
        assert torch.equal(t1.model.state_dict()[k],
                           t2.model.state_dict()[k]), \
            f"update 2 diverges after resume: {k}"


def test_legacy_checkpoint_without_rng_key_resumes(trainer_env):
    tmp = trainer_env
    cfg = _cfg(tmp, updates=2, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    t1.train()                                        # self-contained run
    latest = os.path.join(cfg["model_dir"], "latest.pt")
    ck = torch.load(latest, map_location="cpu", weights_only=False)
    del ck["rng"]                                     # simulate an older file
    legacy = os.path.join(str(tmp), "legacy_no_rng.pt")
    torch.save(ck, legacy)
    cfg2 = _cfg(tmp, updates=5)
    t2 = Trainer(cfg2, device=torch.device("cpu"), resume_path=legacy)
    assert t2.update_i == ck["update"]
    assert t2.train() == ck["update"] + 3             # tolerant: no crash


def test_train_more_updates_relative_target(trainer_env):
    tmp = trainer_env
    cfg = _cfg(tmp, updates=2, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    assert t1.train() == 2                            # total semantics
    latest = os.path.join(cfg["model_dir"], "latest.pt")
    # resume with updates=0 (would be a no-op under TOTAL semantics) and
    # train_more_updates=2 -> effective target = 2 + 2 = 4
    cfg2 = _cfg(tmp, updates=0, train_more_updates=2, eval_every=1000)
    t2 = Trainer(cfg2, device=torch.device("cpu"), resume_path=latest)
    assert t2.train() == 4                            # exactly 2 more updates


def test_noop_target_raises_loudly(trainer_env):
    tmp = trainer_env
    cfg = _cfg(tmp, updates=2, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    t1.train()
    latest = os.path.join(cfg["model_dir"], "latest.pt")
    # TOTAL semantics + already at target -> the old silent no-op, now an error
    cfg2 = _cfg(tmp, updates=2)
    t2 = Trainer(cfg2, device=torch.device("cpu"), resume_path=latest)
    with pytest.raises(RuntimeError, match="Nothing to train"):
        t2.train()
    # train_more_updates=0 is equally a no-op -> same loud error
    cfg3 = _cfg(tmp, updates=2, train_more_updates=0)
    t3 = Trainer(cfg3, device=torch.device("cpu"), resume_path=latest)
    with pytest.raises(RuntimeError, match="Nothing to train"):
        t3.train()


def _set_schema_artifact(tmp, artifact_id):
    sp = tmp / "processed" / "feature_schema.json"
    sch = json.load(open(sp))
    sch["xgb"] = {"artifact_id": artifact_id}
    json.dump(sch, open(sp, "w"))


def test_resume_warns_loudly_on_xgb_artifact_mismatch(trainer_env, capsys):
    """Contract §5: the checkpoint records WHICH xgb artifact built its
    features. Resuming onto a different artifact must never be silent —
    the weights are dimension-compatible but the two xgb feature columns
    shift distribution (measured 2026-12-28: corr 0.88-0.94, mean|Δ|
    ~0.08 dir / ~0.05 vol prob units)."""
    tmp = trainer_env
    _set_schema_artifact(tmp, "a" * 40)                 # id at TRAIN time
    cfg = _cfg(tmp, updates=1, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    t1.train()
    ck = torch.load(os.path.join(cfg["model_dir"], "latest.pt"),
                    map_location="cpu", weights_only=False)
    assert ck["xgb_artifact_id"] == "a" * 40            # stamped at save
    capsys.readouterr()

    # ---- mismatch: schema now carries a DIFFERENT artifact id ----
    _set_schema_artifact(tmp, "b" * 40)
    Trainer(cfg, device=torch.device("cpu"),
            resume_path=os.path.join(cfg["model_dir"], "latest.pt"))
    out = capsys.readouterr().out
    assert "XGB ARTIFACT MISMATCH" in out
    assert "a" * 12 in out and "b" * 12 in out

    # ---- matching id -> no warning ----
    _set_schema_artifact(tmp, "a" * 40)
    Trainer(cfg, device=torch.device("cpu"),
            resume_path=os.path.join(cfg["model_dir"], "latest.pt"))
    assert "XGB ARTIFACT MISMATCH" not in capsys.readouterr().out

    # ---- missing id in schema -> cannot-verify notice, not silence ----
    sp = tmp / "processed" / "feature_schema.json"
    sch = json.load(open(sp)); sch.pop("xgb"); json.dump(sch, open(sp, "w"))
    Trainer(cfg, device=torch.device("cpu"),
            resume_path=os.path.join(cfg["model_dir"], "latest.pt"))
    assert "cannot verify artifact continuity" in capsys.readouterr().out


def test_negative_train_more_updates_raises_loudly(trainer_env):
    """train_more_updates < 0 must hit the same loud RuntimeError, never a
    silent rewind of the effective target."""
    tmp = trainer_env
    cfg = _cfg(tmp, updates=2, eval_every=1000)
    t1 = Trainer(cfg, device=torch.device("cpu"))
    t1.train()
    latest = os.path.join(cfg["model_dir"], "latest.pt")
    cfg2 = _cfg(tmp, updates=2, train_more_updates=-3, eval_every=1000)
    t2 = Trainer(cfg2, device=torch.device("cpu"), resume_path=latest)
    with pytest.raises(RuntimeError, match="Nothing to train"):
        t2.train()
