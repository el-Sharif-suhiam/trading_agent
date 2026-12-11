"""Distillation: the current (v2) genius teaches the new (v3) brain.

Why: sacred rule #12 — never retrain from scratch. The v2 model holds
thousands of updates of market understanding; distillation transfers it
by matching the new model's action distributions and value estimates to
the teacher's on thousands of real windows, BEFORE the new model starts
its own PPO training. Nothing is lost; the successor starts as a young
genius with an elder's memory.

Contract v2 (docs/CONTRACT_v2.md §6):
  - The student obs row = [M_student market | 5 portfolio-state]; the legacy
    teacher expects [92 market | 5 state]. The teacher's market count is
    ALWAYS derived from the teacher checkpoint itself (state_dim - 5, with a
    weight-shape cross-check) — never hardcoded — so distillation works for
    ANY (student_market_count, teacher_market_count) pair.
  - Teacher obs = concat(student[..., :teacher_market_count],
    student[..., -5:]) — NEVER a prefix slice through the state cols (the
    old prefix slice misaligned the frame flag and dropped drawdown/time).
  - The teacher architecture is reconstructed from the checkpoint's own
    config and its state_dict is verified key-by-key/shape-by-shape BEFORE
    loading — no silent key dropping.

Usage:
    python -m src.distill --teacher models/stable_v2_backup.pt --student-out models/distilled.pt
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch

from .dataset import AssetDataset
from .model import TradingAgent
from .model.ckpt import (CheckpointCompatError, build_ckpt_metadata,
                         state_dict_problems, state_dict_input_dim,
                         strip_orig_mod)

PORTFOLIO_STATE_COUNT = 5


def teacher_state_dim_from_ckpt(ck, ckpt_path=None):
    """Teacher obs width from the checkpoint's OWN metadata (contract §6).

    Prefers the declared `state_dim`, cross-checks against the first Linear
    layer's weight shape; raises CheckpointCompatError if they disagree or
    neither is derivable.
    """
    where = f" (checkpoint: {ckpt_path})" if ckpt_path else ""
    declared = ck.get("state_dim") if isinstance(ck, dict) else None
    weights_dim = state_dict_input_dim(ck.get("model", {}) or {})
    if declared is not None and weights_dim is not None and int(declared) != weights_dim:
        raise CheckpointCompatError(
            f"teacher checkpoint metadata inconsistent{where}: declared "
            f"state_dim={int(declared)} but first Linear weight implies "
            f"input dim {weights_dim}")
    dim = int(declared) if declared is not None else weights_dim
    if dim is None:
        raise CheckpointCompatError(
            f"cannot derive teacher state_dim{where}: no state_dim metadata "
            "and no Linear weight found in the state_dict")
    if dim <= PORTFOLIO_STATE_COUNT:
        raise CheckpointCompatError(
            f"teacher state_dim={dim}{where} leaves no market features "
            f"(must exceed portfolio_state_count={PORTFOLIO_STATE_COUNT})")
    return dim


def build_teacher_obs(x, teacher_state_dim):
    """Map student windows [B, T, W, F_student] to teacher obs [B, T, W*3, teacher_state_dim].

    Row layout (contract v2 §1/§6): the LAST 5 columns of every row are
    [position, pnl, drawdown, timefrac, frame]; the market features occupy
    the first F_student-5 columns. The teacher knows only its own
    teacher_market_count = teacher_state_dim - 5 market columns, so:

        teacher_market = student_market[..., :teacher_market_count]
        teacher_state  = student_state  (LAST 5 cols, verbatim)
        teacher_row    = concat(teacher_market, teacher_state)

    The old prefix slice `x[..., :teacher_state_dim]` was WRONG for any
    student wider than the teacher: with student=[94|5]=99 and teacher=97 it
    kept 94 market + only the first 3 state cols — dropping drawdown/time and
    misaligning the frame flag (encode_windows splits fine/coarse on the last
    column!). Coarse frames (4h/12h) are rebuilt from the last 96 fine rows
    exactly as the v2 environment aggregated them; their frame flag is set
    to 1 (fine rows keep frame=0 from the student obs).
    """
    B, T, W, F = x.shape
    teacher_market_count = teacher_state_dim - PORTFOLIO_STATE_COUNT
    # The student row is [student_market... | 5 state]; slicing the teacher's
    # market prefix is safe iff at least the 5 state columns remain outside
    # it (student_market >= teacher_market). F - teacher_market_count ==
    # (dropped market cols) + 5, so it must be >= 5 — for schema v2 student
    # (94) vs legacy teacher (92) it is 7, never exactly 5.
    if F - teacher_market_count < PORTFOLIO_STATE_COUNT:
        raise CheckpointCompatError(
            f"build_teacher_obs: student obs width F={F} is incompatible with "
            f"teacher_state_dim={teacher_state_dim}: the teacher's market "
            f"slice ({teacher_market_count} cols) must leave the "
            f"{PORTFOLIO_STATE_COUNT} portfolio-state columns intact "
            f"(F - teacher_market_count={F - teacher_market_count} < "
            f"{PORTFOLIO_STATE_COUNT}). Student layout must be "
            "[market... | 5 state] with student_market_count >= "
            "teacher_market_count.")
    market = x[..., :teacher_market_count]
    state = x[..., -PORTFOLIO_STATE_COUNT:]
    fm = torch.cat([market, state], dim=-1)          # [B,T,W,teacher_state_dim]
    if W < 96:
        raise CheckpointCompatError(
            f"build_teacher_obs needs W>=96 fine rows to rebuild coarse frames, got W={W}")
    c4 = fm[:, :, -96:, :].reshape(B, T, 24, 4, teacher_state_dim).mean(dim=3)
    c12 = fm[:, :, -96:, :].reshape(B, T, 8, 12, teacher_state_dim).mean(dim=3)
    c4[..., -1] = 1.0; c12[..., -1] = 1.0            # coarse rows: frame=1
    return torch.cat([fm, c4, c12], dim=2)           # [B, T, W+24+8, teacher_state_dim]


def sample_batch(ds, rng, batch, seq_len, window):
    """Sample [B, T, W, F] observation tensors from real training windows.
    Windows are fine-only (the fine window, default 160, rows + 5 state
    cols); coarse frames are rebuilt from the same fine rows by
    build_teacher_obs for the TEACHER only.

    Student row layout (contract v2 §1): [market... | 5 state] with state
    cols LAST — [position, pnl, drawdown, timefrac, frame]. Neutral state =
    flat, no position, frame flag 0 (fine) for ALL student rows: the
    action-distribution transfer is about market reading, and encode_windows
    must see valid flags (all-fine) for both student and teacher paths.
    """
    B, T, W = batch, seq_len, window
    Fdim = ds.feature_count + PORTFOLIO_STATE_COUNT
    out = np.empty((B, T, W, Fdim), dtype=np.float32)
    starts = []
    for b in range(B):
        a, s = ds.sample(rng, steps=T + W + 8, window=W)
        starts.append((a, s))
    for t in range(T):
        for b, (a, s) in enumerate(starts):
            i = s + t
            if i + 1 >= a["end"]:
                i = a["end"] - 2
            feat = a["features"][i - W + 1:i + 1]
            # portfolio-state columns: neutral (flat, no position). Frame
            # flag (last col) stays exactly 0.0 — fine rows.
            state = np.zeros((W, PORTFOLIO_STATE_COUNT), dtype=np.float32)
            state[:, 2] = 0.0  # drawdown at peak → 0
            state[:, 3] = t / T * 2 - 1  # time fraction
            state[:, 4] = 0.0  # frame flag: 0 = fine
            out[b, t] = np.concatenate([feat, state], axis=1)
    return out


def v2_agent(feature_count, cfg):
    """Rebuild the v2 architecture (no reviewer, 3-frame obs) to load the
    teacher checkpoint. v3's real definition is the current agent.py."""
    import torch.nn as nn
    from .model.agent import TimeframeGating

    class V2(nn.Module):
        def __init__(self, input_size, encoder_size=256, hidden_size=256, num_gru_layers=3):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_size, encoder_size), nn.LayerNorm(encoder_size), nn.Tanh(),
                nn.Linear(encoder_size, encoder_size), nn.Tanh())
            self.frame_gate = TimeframeGating(encoder_size)
            self.attn_q = nn.Linear(encoder_size, 64)
            self.attn_k = nn.Linear(encoder_size, 64)
            self.gru = nn.GRU(encoder_size, hidden_size, num_layers=num_gru_layers, batch_first=True)
            self.policy = nn.Sequential(nn.Linear(hidden_size, 64), nn.Tanh())
            self.alpha = nn.Linear(64, 1)
            self.beta = nn.Linear(64, 1)
            self.value = nn.Sequential(nn.Linear(hidden_size, 64), nn.Tanh(), nn.Linear(64, 1))
            self.num_layers = num_gru_layers
            self.apply(self._init)

        @staticmethod
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight); nn.init.constant_(m.bias, 0)

        def encode_windows(self, x):
            b, t, w, f = x.shape
            flat = x.reshape(b * t, w, f)
            e = self.encoder(flat)
            fine_mask = (flat[..., -1] < 0.5)
            n_fine = fine_mask.sum(1, keepdim=True).clamp(min=1)
            n_coarse = (w - fine_mask.sum(1, keepdim=True)).clamp(min=1)
            fine = (e * fine_mask.unsqueeze(-1)).sum(1) / n_fine
            coarse = (e * (~fine_mask).unsqueeze(-1)).sum(1) / n_coarse
            mixed = self.frame_gate(fine, coarse)
            q = self.attn_q(mixed); k = self.attn_k(coarse)
            aff = torch.sigmoid((q * k).sum(-1))
            attended = mixed + aff.unsqueeze(-1) * coarse
            return attended.reshape(b, t, -1)

        def forward(self, x, h=None):
            z = self.encode_windows(x)
            y, h = self.gru(z, h)
            q = self.policy(y[:, -1])
            alpha = torch.nn.functional.softplus(self.alpha(q)) + 0.05
            beta = torch.nn.functional.softplus(self.beta(q)) + 0.05
            value = self.value(y[:, -1]).squeeze(-1)
            return torch.distributions.Beta(alpha.squeeze(-1), beta.squeeze(-1)), value, h

        def forward_sequence(self, x, h=None):
            z = self.encode_windows(x)
            y, h = self.gru(z, h)
            q = self.policy(y)
            alpha = torch.nn.functional.softplus(self.alpha(q)) + 0.05
            beta = torch.nn.functional.softplus(self.beta(q)) + 0.05
            value = self.value(y).squeeze(-1)
            return torch.distributions.Beta(alpha.squeeze(-1), beta.squeeze(-1)), value, h

    return V2(feature_count + 5,
              cfg.get("encoder_size", 256), cfg.get("hidden_size", 256),
              cfg.get("num_gru_layers", 3))


def _feature_names(ds):
    """Ordered market-feature names from the first processed file header."""
    f = os.path.join(ds.processed_dir, ds.manifest.iloc[0].file)
    cols = [c for c in pd.read_csv(f, nrows=0).columns
            if c not in ("datetime", "close")]
    return cols


def _xgb_artifact_id(cfg, processed_dir):
    """Identity of the xgb artifact that built the features (contract §2)."""
    schema_path = os.path.join(processed_dir, "feature_schema.json")
    if os.path.exists(schema_path):
        try:
            with open(schema_path) as fh:
                return json.load(fh).get("xgb", {}).get("artifact_id")
        except (ValueError, OSError):
            return None
    return cfg.get("xgb_artifact_id")


def distill(teacher_path, out_path, cfg, device, epochs=6, batches=200,
            batch=32, seq_len=32, lr=3e-4):
    """Distill the legacy teacher into a fresh student over real windows.

    The student's market count comes from the LIVE dataset (schema v2 = 94);
    the teacher's obs width comes from the teacher checkpoint's OWN metadata
    (contract §6) — never hardcoded — so any (student, teacher=92) pair
    works. The saved student checkpoint embeds contract-§5 metadata.
    """
    ck = torch.load(teacher_path, map_location=device, weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise CheckpointCompatError(
            f"teacher checkpoint {teacher_path}: no 'model' state_dict found "
            "— not a trainable-agent checkpoint")

    # ---- teacher: width from ITS OWN metadata, arch from ITS OWN config ----
    teacher_state_dim = teacher_state_dim_from_ckpt(ck, ckpt_path=teacher_path)
    teacher_market_count = teacher_state_dim - PORTFOLIO_STATE_COUNT
    tcfg = ck.get("config") or {}
    teacher = v2_agent(teacher_market_count, tcfg).to(device)

    # STRICT key/shape verification BEFORE loading (contract §6: no silent
    # key dropping — a mismatch must name exactly what is missing/odd)
    teacher_state = strip_orig_mod(ck["model"])
    problems = state_dict_problems(teacher.state_dict(), teacher_state)
    if problems:
        raise CheckpointCompatError(
            f"teacher checkpoint {teacher_path} does not match the "
            f"reconstructed v2 architecture (state_dim={teacher_state_dim}, "
            f"market_features={teacher_market_count}, cfg="
            f"encoder={tcfg.get('encoder_size', 256)}, "
            f"hidden={tcfg.get('hidden_size', 256)}, "
            f"gru_layers={tcfg.get('num_gru_layers', 3)}):\n  "
            + "\n  ".join(problems))
    teacher.load_state_dict(teacher_state, strict=True)
    teacher.eval()

    # ---- student: whatever the live dataset provides (+5 state cols) ----
    ds = AssetDataset(cfg["processed_dir"], "train", cfg["window"])
    student_market_count = ds.feature_count
    student = TradingAgent(student_market_count + PORTFOLIO_STATE_COUNT,
                           cfg["encoder_size"], cfg["hidden_size"],
                           cfg["num_gru_layers"],
                           review_size=cfg.get("review_size", 256)).to(device)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    rng = np.random.default_rng(cfg.get("seed", 42))

    print(f"distilling {teacher_path} -> {out_path} | student obs="
          f"{student_market_count + PORTFOLIO_STATE_COUNT} "
          f"({student_market_count} market) -> teacher obs={teacher_state_dim} "
          f"({teacher_market_count} market) | batches={batches} batch={batch} "
          f"seq={seq_len}")
    for ep in range(epochs):
        tot = 0.0
        for it in range(batches):
            win = sample_batch(ds, rng, batch, seq_len, cfg["window"])
            x = torch.from_numpy(win).to(device)
            with torch.no_grad():
                td, tv, _ = teacher.forward_sequence(
                    build_teacher_obs(x, teacher_state_dim))
                t_mean = td.concentration1 / (td.concentration1 + td.concentration0)
            sd, sv, _ = student.forward_sequence(x)
            s_mean = sd.concentration1 / (sd.concentration1 + sd.concentration0)
            # match means (action), match concentration scale softly, match
            # values. Value magnitudes dwarf action means (log-return scale),
            # so the value loss is scaled to keep both terms comparable.
            act_loss = (s_mean - t_mean).pow(2).mean()
            conc_loss = ((sd.concentration1 + sd.concentration0) -
                         (td.concentration1 + td.concentration0).clamp(min=0.1)
                         ).abs().mean() * 0.1
            val_loss = (sv - tv).pow(2).mean() * 0.05
            loss = act_loss + conc_loss + val_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        print(f"epoch {ep+1}/{epochs}: distill loss {tot/batches:.5f}")

    # ---- save with contract-§5 metadata embedded (top-level keys) ----
    meta = build_ckpt_metadata(
        _feature_names(ds), student_market_count, PORTFOLIO_STATE_COUNT,
        cfg, _xgb_artifact_id(cfg, ds.processed_dir),
        arch_version="v3-distilled")
    out_ck = {"model": student.state_dict(), "update": 0,
              "best_val": -float("inf"), "stable_val": -float("inf"),
              "config": cfg, "distilled_from": str(teacher_path),
              "feature_count": student_market_count}
    out_ck.update(meta)
    torch.save(out_ck, out_path)
    print(f"saved distilled student -> {out_path} (state_dim="
          f"{meta['state_dim']}, schema v{meta['feature_schema_version']})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="models/stable.pt")
    p.add_argument("--student-out", default="models/distilled.pt")
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=32)
    a = p.parse_args()
    cfg = json.load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    distill(a.teacher, a.student_out, cfg, device, epochs=a.epochs,
            batches=a.batches, batch=a.batch, seq_len=a.seq_len)


if __name__ == "__main__":
    main()
