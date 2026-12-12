"""Core neural blocks: stat-conditioned unit encoder, FiLM transformer, shared board encoder."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """LayerNorm + SiLU feed-forward block."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(d_hidden, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StatConditionedUnitEncoder(nn.Module):
    """Encodes a unit from its real stats, items and a gated residual identity.

    Token-level ID dropout (training only) removes the whole identity vector of a unit with
    probability ``id_token_dropout`` so that the network cannot memorize "champion X is
    strong" and has to read strength from the 32 stat features.
    """

    def __init__(
        self, num_units: int, num_items: int, d_model: int, id_token_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.id_token_dropout = float(id_token_dropout)
        self.stat_mlp = nn.Sequential(
            nn.Linear(32, d_model), nn.LayerNorm(d_model), nn.SiLU(),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.item_emb = nn.Embedding(num_items, d_model // 2, padding_idx=0)
        self.item_proj = nn.Linear(d_model // 2, d_model)
        self.id_emb = nn.Embedding(num_units, d_model, padding_idx=0)
        self.id_gate = nn.Parameter(torch.full((1,), 0.1))
        self.out_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
            self.id_emb.weight[0].zero_()

    def forward(
        self, unit_cont: torch.Tensor, unit_ids: torch.Tensor, item_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``pad_mask``: ``[B, N]`` bool, True for real units. Returns ``[B, N, d]``."""
        x = self.stat_mlp(unit_cont)
        items = self.item_proj(self.item_emb(item_ids).sum(dim=2))
        ids = self.id_emb(unit_ids)
        gate = self.id_gate * ids
        if self.training and self.id_token_dropout > 0:
            keep = torch.empty(ids.shape[:2], device=ids.device).bernoulli_(1.0 - self.id_token_dropout)
            gate = gate * keep.unsqueeze(-1)
        out = self.out_norm(x + items + gate)
        return out * pad_mask.unsqueeze(-1).to(out.dtype)


class FiLMTransformerLayer(nn.Module):
    """Pre-LN transformer encoder layer modulated by a context vector.

    ``x = x + (1 + gamma) * Attn(LN(x)) + beta`` followed by a standard FFN block.
    ``film_gen`` is zero-initialized so that the layer starts as a plain transformer.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )
        self.film_gen = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        gamma, beta = self.film_gen(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        h = self.norm1(x)
        key_padding = None if pad_mask is None else ~pad_mask
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding, need_weights=False)
        x = x + (1.0 + gamma) * attn_out + beta
        return x + self.ffn(self.norm2(x))


class SharedBoardEncoder(nn.Module):
    """Unit encoder + FiLM transformer with a learnable ``[BOARD_CLS]`` token.

    The CLS token (shifted by the context) is always part of the sequence, so a board with
    zero units ("open fort") never produces an all-masked attention row (NaN).
    """

    def __init__(
        self, num_units: int, num_items: int, d_model: int = 128, n_heads: int = 4,
        d_ff: int = 256, n_layers: int = 3, dropout: float = 0.1, id_token_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.unit_encoder = StatConditionedUnitEncoder(num_units, num_items, d_model, id_token_dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_cond = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList(
            FiLMTransformerLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.zeros_(self.cls_cond.weight)
        nn.init.zeros_(self.cls_cond.bias)

    def forward(
        self, unit_cont: torch.Tensor, unit_ids: torch.Tensor, item_ids: torch.Tensor,
        pad_mask: torch.Tensor, cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(seq [B, 1+N, d], g [B, d], full_mask [B, 1+N])``."""
        b = unit_cont.shape[0]
        units = self.unit_encoder(unit_cont, unit_ids, item_ids, pad_mask)
        cls = self.cls_token + self.cls_cond(cond).unsqueeze(1)
        seq = torch.cat([cls.expand(b, -1, -1), units], dim=1)
        full_mask = torch.cat(
            [torch.ones(b, 1, dtype=torch.bool, device=unit_cont.device), pad_mask], dim=1
        )
        for layer in self.layers:
            seq = layer(seq, cond, full_mask)
        seq = self.final_norm(seq)
        return seq, seq[:, 0], full_mask
