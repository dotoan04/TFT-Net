"""Ensemble surrogate combat model.

``SurrogateCombatNet`` scores a board with a solo head and compares two boards through a
bidirectional cross-attention.  The win logit

    logit(A, B) = (solo_a - solo_b) + (psi([g_a, m_ab]) - psi([g_b, m_ba]))

is exactly antisymmetric: ``logit(A, B) + logit(B, A) == 0`` up to float rounding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from tft_rl.config import ModelConfig
from tft_rl.models.layers import MLP, SharedBoardEncoder

Board = Mapping[str, torch.Tensor]


class PlackettLuceLoss(nn.Module):
    """Vectorized Plackett-Luce negative log-likelihood over an 8-player lobby.

    ``scores`` / ``placements``: ``[B, 8]`` (placement 1 = best).  The last ranked item is
    deterministic and excluded; ``top_k_weights`` scales the remaining terms by rank.
    """

    def __init__(self, top_k_weights: Iterable[float] | None = None, n_players: int = 8) -> None:
        super().__init__()
        weights = list(top_k_weights) if top_k_weights is not None else [1.0] * (n_players - 1)
        if len(weights) != n_players - 1:
            raise ValueError(f"top_k_weights must have {n_players - 1} entries")
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, scores: torch.Tensor, placements: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(placements, dim=-1, stable=True)
        s = torch.gather(scores, -1, order)
        rev = torch.flip(s, dims=[-1])
        denom = torch.flip(torch.logcumsumexp(rev, dim=-1), dims=[-1])
        loglik = s - denom
        w = self.weights.to(scores.dtype)
        return -(loglik[:, :-1] * w).sum(dim=-1).mean() / w.sum()


class SurrogateCombatNet(nn.Module):
    """Board encoder + solo score + antisymmetric pairwise win logit + alive-count head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.portal_proj = nn.Linear(cfg.d_portal, d)
        self.aug_proj = nn.Linear(cfg.d_aug, d)
        self.cond_fuse = MLP(2 * d, d, d)
        self.encoder = SharedBoardEncoder(
            cfg.num_units_vocab, cfg.num_items_vocab, d, cfg.n_heads, cfg.d_ff, cfg.n_layers,
            cfg.dropout, cfg.id_token_dropout,
        )
        self.cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=0.0, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.solo_score_head = MLP(d, d, 1)
        self.psi = MLP(2 * d, d, 1)
        self.alive_head = MLP(2 * d, d, 1)

    # -- encoding --------------------------------------------------------------------------
    def context(self, board: Board) -> torch.Tensor:
        """Fuse portal and (masked mean pooled) augment embeddings into the FiLM context."""
        z_portal = self.portal_proj(board["portal"])
        z_aug = self.aug_proj(board["aug_vec"])
        m = board["aug_mask"].to(z_aug.dtype).unsqueeze(-1)
        z_aug = (z_aug * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cond_fuse(torch.cat([z_portal, z_aug], dim=-1))

    def encode(self, board: Board) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = self.context(board)
        return self.encoder(
            board["unit_cont"], board["unit_ids"], board["item_ids"], board["mask"], cond
        )

    def solo_score(self, board: Board) -> torch.Tensor:
        _, g, _ = self.encode(board)
        return self.solo_from(g)

    def solo_from(self, g: torch.Tensor) -> torch.Tensor:
        """Solo strength score from an already encoded board embedding ``[B, d]``."""
        return self.solo_score_head(g).squeeze(-1)

    # alias used by the PPO-side evaluation helper
    score_board = solo_score

    def pair_logits(
        self, g_a: torch.Tensor, seq_a: torch.Tensor, mask_a: torch.Tensor,
        g_b: torch.Tensor, seq_b: torch.Tensor, mask_b: torch.Tensor,
    ) -> torch.Tensor:
        m_ab = self._cross(g_a, seq_b, mask_b)
        m_ba = self._cross(g_b, seq_a, mask_a)
        solo = self.solo_score_head(g_a).squeeze(-1) - self.solo_score_head(g_b).squeeze(-1)
        return solo + (
            self.psi(torch.cat([g_a, m_ab], dim=-1)).squeeze(-1)
            - self.psi(torch.cat([g_b, m_ba], dim=-1)).squeeze(-1)
        )

    def _cross(self, q: torch.Tensor, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """CLS of one board queries the (CLS + unit) sequence of the other board."""
        pad = ~mask  # ``mask`` already covers the CLS position (index 0)
        out = self.cross_attn(q.unsqueeze(1), seq, seq, key_padding_mask=pad, need_weights=False)[0]
        return self.cross_norm(out.squeeze(1))

    def forward(self, board_a: Board, board_b: Board) -> dict[str, torch.Tensor]:
        seq_a, g_a, mask_a = self.encode(board_a)
        seq_b, g_b, mask_b = self.encode(board_b)
        win_logit = self.pair_logits(g_a, seq_a, mask_a, g_b, seq_b, mask_b)
        m_ab = self._cross(g_a, seq_b, mask_b)
        m_ba = self._cross(g_b, seq_a, mask_a)
        n_a = board_a["mask"].sum(-1).to(win_logit.dtype)
        n_b = board_b["mask"].sum(-1).to(win_logit.dtype)
        alive_a = 1.0 + (n_a - 1.0).clamp(min=0.0) * torch.sigmoid(self.alive_head(torch.cat([g_a, m_ab], dim=-1)).squeeze(-1))
        alive_b = 1.0 + (n_b - 1.0).clamp(min=0.0) * torch.sigmoid(self.alive_head(torch.cat([g_b, m_ba], dim=-1)).squeeze(-1))
        return {
            "win_logit": win_logit,
            "solo_a": self.solo_score_head(g_a).squeeze(-1),
            "solo_b": self.solo_score_head(g_b).squeeze(-1),
            "alive_a": alive_a,
            "alive_b": alive_b,
            "count_a": n_a,
            "count_b": n_b,
        }

    # -- weight transfer to TFT-Net v2 -----------------------------------------------------
    def export_backbone(self) -> dict[str, torch.Tensor]:
        """State dict of the modules shared with TFT-Net v2."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith("encoder.unit_encoder."):
                out["unit_encoder." + k[len("encoder.unit_encoder."):]] = v.detach().clone()
            elif k.split(".")[0] in ("portal_proj", "aug_proj", "cond_fuse"):
                out[k] = v.detach().clone()
        return out


class SurrogateEnsemble(nn.Module):
    """``M`` independent networks with an uncertainty-penalized ("safe") win probability."""

    def __init__(self, models: list[SurrogateCombatNet], lambda_unc: float = 1.0) -> None:
        super().__init__()
        if not models:
            raise ValueError("SurrogateEnsemble needs at least one model")
        self.models = nn.ModuleList(models)
        self.lambda_unc = float(lambda_unc)

    @property
    def n_models(self) -> int:
        return len(self.models)

    def train(self, mode: bool = True) -> "SurrogateEnsemble":  # noqa: D102
        # Dropout / ID-dropout must stay off: the ensemble variance should come from the
        # different weights only, not from stochastic masks.
        return super().train(False)

    def _cross(self, q: torch.Tensor, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """CLS of one board queries the (CLS + unit) sequence of the other board."""
        pad = ~mask  # ``mask`` already covers the CLS position (index 0)
        out = self.cross_attn(q.unsqueeze(1), seq, seq, key_padding_mask=pad, need_weights=False)[0]
        return self.cross_norm(out.squeeze(1))

    def forward(self, board_a: Board, board_b: Board) -> dict[str, torch.Tensor]:
        logits, alive_a, alive_b = [], [], []
        for model in self.models:
            out = model(board_a, board_b)
            logits.append(out["win_logit"])
            alive_a.append(out["alive_a"])
            alive_b.append(out["alive_b"])
        probs = torch.stack(logits).float().sigmoid()          # [M, B]
        mean = probs.mean(0)
        std = probs.std(0, unbiased=False) if len(self.models) > 1 else torch.zeros_like(mean)
        lam = self.lambda_unc
        return {
            "mean_prob": mean,
            "std_prob": std,
            "safe_win_prob": torch.clamp(mean - lam * std, 0.0, 1.0),
            "safe_win_prob_b": torch.clamp((1.0 - mean) - lam * std, 0.0, 1.0),
            "alive_a": torch.stack(alive_a).mean(0),
            "alive_b": torch.stack(alive_b).mean(0),
        }

    evaluate_safe_matchup = forward

    @torch.no_grad()
    def score_boards(self, board: Board) -> torch.Tensor:
        """Mean solo score (higher = stronger), used by bots / evaluation."""
        return torch.stack([m.solo_score(board) for m in self.models]).mean(0)

    # -- persistence ------------------------------------------------------------------------
    def config_dict(self) -> dict[str, Any]:
        return {
            "model": self.models[0].cfg.model_dump(),
            "lambda_unc": self.lambda_unc,
            "n_models": self.n_models,
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"config": self.config_dict(), "state_dicts": [m.state_dict() for m in self.models]}
        if extra:
            payload["extra"] = extra
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "SurrogateEnsemble":
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        cfg = ModelConfig.model_validate(payload["config"]["model"])
        models = []
        for sd in payload["state_dicts"]:
            m = SurrogateCombatNet(cfg)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
        ens = cls(models, payload["config"]["lambda_unc"])
        ens.eval()
        return ens


def pairwise_bce_loss(win_logit: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
    """Soft-target BCE on the pairwise win logit."""
    return F.binary_cross_entropy_with_logits(win_logit, target_prob.to(win_logit.dtype))


def alive_loss(alive_pred: torch.Tensor, alive_target: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 on the predicted survivor count (clamped to ``[1, count]``)."""
    target = torch.minimum(alive_target.to(alive_pred.dtype), count.clamp(min=1.0))
    return F.smooth_l1_loss(alive_pred, torch.clamp(target, min=1.0))
