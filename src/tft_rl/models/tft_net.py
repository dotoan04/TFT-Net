"""TFT-Net v2: FiLM transformer backbone, inter-round GRU memory and autoregressive pointer heads.

Input sequence (46 tokens): ``Global[1] + OwnedUnits[20] + Shop[5] + ItemBench[10] +
Opponents[7] + AugmentOptions[3]``, every group tagged with a learned entity-type embedding.

Action factorization (pointer heads):
  1. ``head_type``: 13 action types.
  2. ``q_src``: pointer over Shop[5] (BUY), Owned[20] (SELL / MOVE) or ItemBench[10] (EQUIP).
  3. ``q_dst``: pointer over 28 hexes + 1 bench slot (MOVE) or Owned[20] (EQUIP), conditioned
     on the embedding of the selected source entity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tft_rl.config import ModelConfig
from tft_rl.constants import (
    ACT_BUY,
    ACT_EQUIP,
    ACT_MOVE,
    ACT_SELL,
    N_AUG_SLOTS,
    N_ITEM_SLOTS,
    NUM_ACT_TYPES,
    NUM_ENTITY_TYPES,
    NUM_HEXES,
)
from tft_rl.models.layers import MLP, FiLMTransformerLayer, StatConditionedUnitEncoder

NEG_INF = -1e9
N_SRC = 20 + 5 + 10                        # owned + shop + item bench
N_DST = NUM_HEXES + 1 + 20                 # hexes + bench + owned
SRC_SHOP = slice(20, 25)
SRC_OWNED = slice(0, 20)
SRC_ITEM = slice(25, 35)
DST_OWNED = slice(NUM_HEXES + 1, NUM_HEXES + 1 + 20)


def _group_mask(group: str, idx: torch.Tensor, n: int) -> torch.Tensor:
    """``[B, n]`` mask that keeps only the indices belonging to ``group``."""
    return torch.nn.functional.one_hot(idx, n).bool()


@dataclass
class PolicyOutput:
    type_logp: torch.Tensor        # [B]
    src_logp: torch.Tensor         # [B] (0 when unused)
    dst_logp: torch.Tensor         # [B] (0 when unused)
    entropy: torch.Tensor          # [B] sum over the heads actually used
    logp: torch.Tensor             # [B] total
    type_logits: torch.Tensor      # [B, 13]
    value: torch.Tensor            # [B]
    value_logits: torch.Tensor     # [B, bins]
    aux_combat: torch.Tensor       # [B]
    aux_place: torch.Tensor        # [B, 8]
    hidden: torch.Tensor           # [B, d]
    # full masked log-probabilities of each head (for KL terms); src/dst are conditioned on
    # the evaluated a_type / src
    type_logp_all: Optional[torch.Tensor] = None   # [B, 13]
    src_logp_all: Optional[torch.Tensor] = None    # [B, 35]
    dst_logp_all: Optional[torch.Tensor] = None    # [B, 49]
    needs_src: Optional[torch.Tensor] = None       # [B] bool
    needs_dst: Optional[torch.Tensor] = None       # [B] bool


def policy_kl(p: PolicyOutput, q: PolicyOutput) -> torch.Tensor:
    """``KL(p || q)`` ``[B]`` of the autoregressive policy along the evaluated action:
    KL of the type head plus, where the action uses them, the KL of the src / dst heads
    conditioned on the same type / src.  Both outputs must come from ``evaluate`` on the
    same inputs and actions."""
    def head(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
        # masked entries carry log-prob ~ -1e9 in both: exp(lp) == 0 there, so they add 0
        return (lp.exp() * (lp - lq)).sum(-1)

    kl = head(p.type_logp_all, q.type_logp_all)
    kl = kl + torch.where(p.needs_src, head(p.src_logp_all, q.src_logp_all), torch.zeros_like(kl))
    kl = kl + torch.where(p.needs_dst, head(p.dst_logp_all, q.dst_logp_all), torch.zeros_like(kl))
    return kl


class TFTNetV2(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.d = d
        # --- entity encoders (shared with the surrogate) -----------------------------------
        self.unit_encoder = StatConditionedUnitEncoder(
            cfg.num_units_vocab, cfg.num_items_vocab, d, cfg.id_token_dropout
        )
        self.portal_proj = nn.Linear(cfg.d_portal, d)
        self.aug_proj = nn.Linear(cfg.d_aug, d)
        self.cond_fuse = MLP(2 * d, d, d)
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, d)
        self.global_proj = MLP(cfg.d_global, d, d)
        self.sys2_proj: nn.Linear | None = nn.Linear(d, d) if cfg.use_sys2 else None
        self.opp_proj = MLP(cfg.d_opp, d, d)
        self.shop_extra_proj = nn.Linear(cfg.d_shop_extra, d)
        self.item_bench_proj = nn.Linear(d // 2, d)
        self.layers = nn.ModuleList(
            FiLMTransformerLayer(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)
        )
        self.final_norm = nn.LayerNorm(d)
        # --- memory -------------------------------------------------------------------------
        self.gru = nn.GRUCell(d, d)
        # --- heads ----------------------------------------------------------------------------
        self.head_type = MLP(d, d, NUM_ACT_TYPES)
        self.act_type_emb = nn.Embedding(NUM_ACT_TYPES, d)
        self.src_query = MLP(2 * d, d, d)
        self.key_owned = nn.Linear(d, d)
        self.key_shop = nn.Linear(d, d)
        self.key_item = nn.Linear(d, d)
        self.dst_query = MLP(3 * d, d, d)
        self.hex_keys = nn.Parameter(torch.randn(NUM_HEXES, d) * 0.02)
        self.bench_key = nn.Parameter(torch.randn(1, d) * 0.02)
        self.key_owned_dst = nn.Linear(d, d)
        self.value_head = MLP(d, d, cfg.value_bins)
        self.aux_combat_head = MLP(d, d, 1)
        self.aux_place_head = MLP(d, d, 8)
        self.scale = 1.0 / math.sqrt(d)
        self.apply(self._init_weights)
        self._rezero_residual_id()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=2**0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def _rezero_residual_id(self) -> None:
        with torch.no_grad():
            self.unit_encoder.id_gate.fill_(0.1)
            for layer in self.layers:  # keep FiLM generators at zero after init
                nn.init.zeros_(layer.film_gen.weight)
                nn.init.zeros_(layer.film_gen.bias)
            # Near-uniform initial policy.  The gain sqrt(2) used for the hidden layers leaves
            # the action-type logits with std ~0.7, i.e. a randomly "favourite" action from the
            # first step on; pointer logits are dot products and scale with gain ** 2.
            nn.init.orthogonal_(self.head_type.net[-1].weight, gain=0.01)
            for proj in (self.src_query.net[-1], self.dst_query.net[-1], self.key_owned, self.key_shop,
                         self.key_item, self.key_owned_dst):
                nn.init.orthogonal_(proj.weight, gain=0.3)

    # -- context / tokens ---------------------------------------------------------------------
    def context(self, portal: torch.Tensor, aug_vec: torch.Tensor, aug_mask: torch.Tensor) -> torch.Tensor:
        z_portal = self.portal_proj(portal)
        z_aug = self.aug_proj(aug_vec)
        m = aug_mask.to(z_aug.dtype).unsqueeze(-1)
        z_aug = (z_aug * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cond_fuse(torch.cat([z_portal, z_aug], dim=-1))

    def encode_tokens(self, obs: dict[str, torch.Tensor], g_sys2: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``[B, 46, d]`` token sequence (padding tokens are zeroed)."""
        b = obs["global_vec"].shape[0]
        dev = obs["global_vec"].device
        no_items = torch.zeros(b, self.cfg.n_shop, N_ITEM_SLOTS, dtype=torch.long, device=dev)
        t = self.type_emb.weight
        owned = self.unit_encoder(
            obs["unit_cont"], obs["unit_ids"].long(), obs["item_ids"].long(), obs["owned_mask"] > 0.5
        ) + t[1]
        shop = self.unit_encoder(
            obs["shop_cont"], obs["shop_ids"].long(), no_items, obs["shop_mask"] > 0.5
        ) + self.shop_extra_proj(obs["shop_extra"]) + t[2]
        items = self.item_bench_proj(self.unit_encoder.item_emb(obs["item_bench"].long())) + t[3]
        glob = self.global_proj(obs["global_vec"])
        if self.sys2_proj is not None and g_sys2 is not None:
            glob = glob + self.sys2_proj(g_sys2)
        seq = torch.cat([
            (glob + t[0]).unsqueeze(1), owned, shop, items,
            self.opp_proj(obs["opp"]) + t[4], self.aug_proj(obs["aug_vec"]) + t[5],
        ], dim=1)
        return seq * self._token_presence(obs)

    def _token_presence(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """``[B, 46, 1]`` float mask zeroing padding tokens."""
        b = obs["global_vec"].shape[0]
        ones = obs["global_vec"].new_ones(b, 1)
        always = ones.expand(b, 1 + self.cfg.n_opponents)   # global token + 7 opponents
        return torch.cat([
            always, obs["owned_mask"], obs["shop_mask"], obs["item_mask"],
            ones.expand(b, N_AUG_SLOTS),
        ], dim=1).unsqueeze(-1)

    def backbone(
        self, obs: dict[str, torch.Tensor], hidden: torch.Tensor, is_new_round: torch.Tensor,
        g_sys2: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(feat [B, d], new_hidden [B, d], seq [B, 46, d])``.

        The GRU state is replaced only where ``is_new_round`` is True; inside a planning
        phase the hidden state is carried over unchanged between actions.
        """
        seq = self.trunk(obs, g_sys2)
        z_global = seq[:, 0]
        h_new = self.gru(z_global, hidden)
        flag = (is_new_round > 0.5).to(h_new.dtype).unsqueeze(-1)
        hidden = torch.where(flag > 0.5, h_new, hidden)
        return hidden + z_global, hidden, seq

    def trunk(self, obs: dict[str, torch.Tensor], g_sys2: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Transformer token sequence ``[B, 46, d]`` before the GRU (``seq[:, 0]`` feeds it)."""
        cond = self.context(obs["portal"], obs["aug_vec"], obs["aug_mask"])
        seq = self.encode_tokens(obs, g_sys2)
        for layer in self.layers:
            seq = layer(seq, cond)
        return self.final_norm(seq)

    # -- heads --------------------------------------------------------------------------------
    def src_logits(self, feat: torch.Tensor, seq: torch.Tensor, a_type: torch.Tensor) -> torch.Tensor:
        q = self.src_query(torch.cat([feat, self.act_type_emb(a_type)], dim=-1))
        keys = torch.cat([
            self.key_owned(seq[:, 1:21]), self.key_shop(seq[:, 21:26]), self.key_item(seq[:, 26:36]),
        ], dim=1)
        return torch.einsum("bd,bkd->bk", q, keys) * self.scale

    def dst_logits(
        self, feat: torch.Tensor, seq: torch.Tensor, a_type: torch.Tensor, src: torch.Tensor
    ) -> torch.Tensor:
        e_src = seq[torch.arange(seq.shape[0], device=seq.device), src]
        q = self.dst_query(torch.cat([feat, self.act_type_emb(a_type), e_src], dim=-1))
        keys = torch.cat([
            self.hex_keys.unsqueeze(0).expand(seq.shape[0], -1, -1),
            self.bench_key.unsqueeze(0).expand(seq.shape[0], -1, -1),
            self.key_owned_dst(seq[:, 1:21]),
        ], dim=1)
        return torch.einsum("bd,bkd->bk", q, keys) * self.scale

    def forward(
        self, obs: dict[str, torch.Tensor], hidden: torch.Tensor, is_new_round: torch.Tensor,
        g_sys2: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single forward pass; returns ``(feat, hidden, seq, value_logits)``."""
        feat, hidden, seq = self.backbone(obs, hidden, is_new_round, g_sys2)
        return feat, hidden, seq, self.value_head(feat)

    # -- helpers for rollouts -----------------------------------------------------------------
    @torch.no_grad()
    def act(
        self, obs: dict[str, torch.Tensor], hidden: torch.Tensor, is_new_round: torch.Tensor,
        type_mask: torch.Tensor, src_mask: torch.Tensor, dst_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample one action per batch row.

        ``src_mask`` / ``dst_mask`` are the masks of the type that gets sampled; because the
        src mask depends on the sampled type, callers pass the per-type tables:
        ``type_mask [B,13]``, ``src_mask [B,13,35]``, ``dst_mask [B,35,49]``.
        """
        b = obs["global_vec"].shape[0]
        feat, hidden, seq = self.backbone(obs, hidden, is_new_round)
        type_logits = self.head_type(feat).masked_fill(~type_mask.bool(), NEG_INF)
        a_type = type_logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=type_logits).sample()
        rows = torch.arange(b, device=feat.device)
        s_mask = src_mask[rows, a_type]
        src_logits = self.src_logits(feat, seq, a_type).masked_fill(~s_mask.bool(), NEG_INF)
        needs_src = (a_type == ACT_BUY) | (a_type == ACT_SELL) | (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        src = src_logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=src_logits).sample()
        src = torch.where(needs_src, src, torch.zeros_like(src))
        d_mask = dst_mask[rows, src]
        dst_logits = self.dst_logits(feat, seq, a_type, src).masked_fill(~d_mask.bool(), NEG_INF)
        needs_dst = (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        dst = dst_logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=dst_logits).sample()
        dst = torch.where(needs_dst, dst, torch.zeros_like(dst))
        value = self.value_from_logits(self.value_head(feat))
        logp = self.action_logp(
            feat, seq, a_type, src, dst, type_mask, src_mask[rows, a_type], dst_mask[rows, src]
        )
        return a_type, src, dst, logp, hidden, value

    def bin_centers(self) -> torch.Tensor:
        """Evenly spaced bin centers in symlog space (``[value_min, value_max]``)."""
        cfg = self.cfg
        ref = self.value_head.net[-1].weight
        if getattr(self, "_bins", None) is None or self._bins.device != ref.device or self._bins.dtype != ref.dtype:
            self._bins = torch.linspace(cfg.value_min, cfg.value_max, cfg.value_bins, device=ref.device)
        return self._bins

    def value_from_logits(self, value_logits: torch.Tensor) -> torch.Tensor:
        """Scalar value = ``symexp( E[bin] )``: the expectation is taken in symlog space.

        Decoding as ``E[symexp(bin)]`` instead would bias every prediction upwards (the
        right-most atom alone is worth e^6 ~ 403).
        """
        probs = value_logits.softmax(-1).to(self.bin_centers().dtype)
        return symexp((probs * self.bin_centers()).sum(-1)).float()

    @staticmethod
    def _head_entropy(logp_all: torch.Tensor, mask: torch.Tensor, normalize: bool) -> torch.Tensor:
        """Entropy ``[B]`` of one masked head; with ``normalize`` divided by ln(valid options).

        The normalised value lies in ``[0, 1]`` whatever the number of options, so the
        exploration bonus of an action type does not grow with its number of sub-choices.
        """
        ent = -(logp_all.exp() * logp_all.masked_fill(~mask.bool(), 0.0)).sum(-1)
        if normalize:
            ent = ent / mask.bool().sum(-1).clamp(min=2).log()
        return ent

    def evaluate(
        self, obs: dict[str, torch.Tensor], hidden: torch.Tensor, is_new_round: torch.Tensor,
        a_type: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
        type_mask: torch.Tensor, src_mask: torch.Tensor, dst_mask: torch.Tensor,
        norm_entropy: bool = False, pointer_weight: float = 1.0,
    ) -> PolicyOutput:
        """``entropy`` is the PPO exploration bonus of the sampled action:

        ``H(type) [+ H(src) + H(dst)]`` over the heads the action uses, or with
        ``norm_entropy`` each head divided by ln(valid options) and the pointer heads
        weighted by ``pointer_weight``.
        """
        feat, hidden, seq = self.backbone(obs, hidden, is_new_round)
        b = feat.shape[0]
        rows = torch.arange(b, device=feat.device)
        type_logits = self.head_type(feat).masked_fill(~type_mask.bool(), NEG_INF)
        type_logp_all = F.log_softmax(type_logits, -1)
        type_logp = type_logp_all[rows, a_type]
        type_ent = self._head_entropy(type_logp_all, type_mask, norm_entropy)
        src_logits = self.src_logits(feat, seq, a_type)
        src_logp_all = F.log_softmax(src_logits.masked_fill(~src_mask.bool(), NEG_INF), -1)
        src_logp = src_logp_all[rows, src]
        src_ent = self._head_entropy(src_logp_all, src_mask, norm_entropy)
        dst_logits = self.dst_logits(feat, seq, a_type, src)
        dst_logp_all = F.log_softmax(dst_logits.masked_fill(~dst_mask.bool(), NEG_INF), -1)
        dst_logp = dst_logp_all[rows, dst]
        dst_ent = self._head_entropy(dst_logp_all, dst_mask, norm_entropy)
        needs_src = (a_type == ACT_BUY) | (a_type == ACT_SELL) | (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        needs_dst = (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        src_logp = torch.where(needs_src, src_logp, torch.zeros_like(src_logp))
        dst_logp = torch.where(needs_dst, dst_logp, torch.zeros_like(dst_logp))
        entropy = type_ent + pointer_weight * (
            torch.where(needs_src, src_ent, torch.zeros_like(src_ent))
            + torch.where(needs_dst, dst_ent, torch.zeros_like(dst_ent))
        )
        value_logits = self.value_head(feat)
        logp = type_logp + src_logp + dst_logp
        return PolicyOutput(
            type_logp, src_logp, dst_logp, entropy, logp, type_logits,
            self.value_from_logits(value_logits), value_logits,
            self.aux_combat_head(feat).squeeze(-1), self.aux_place_head(feat), hidden,
            type_logp_all, src_logp_all, dst_logp_all, needs_src, needs_dst,
        )

    @torch.no_grad()
    def action_logp(
        self, feat: torch.Tensor, seq: torch.Tensor, a_type: torch.Tensor, src: torch.Tensor,
        dst: torch.Tensor, type_mask: torch.Tensor, src_mask: torch.Tensor, dst_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Log-probability of a full (type, src, dst) action under the masked policy."""
        rows = torch.arange(feat.shape[0], device=feat.device)
        type_l = F.log_softmax(self.head_type(feat).masked_fill(~type_mask.bool(), NEG_INF), -1)[rows, a_type]
        src_l = F.log_softmax(self.src_logits(feat, seq, a_type).masked_fill(~src_mask.bool(), NEG_INF), -1)
        dst_l = F.log_softmax(self.dst_logits(feat, seq, a_type, src).masked_fill(~dst_mask.bool(), NEG_INF), -1)
        needs_src = (a_type == ACT_BUY) | (a_type == ACT_SELL) | (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        needs_dst = (a_type == ACT_MOVE) | (a_type == ACT_EQUIP)
        src_sel = torch.where(needs_src, src_l[rows, src], torch.zeros_like(type_l))
        dst_sel = torch.where(needs_dst, dst_l[rows, dst], torch.zeros_like(type_l))
        return type_l + src_sel + dst_sel

    # -- persistence / transfer ------------------------------------------------------------------
    def load_surrogate_backbone(self, backbone_state: dict[str, torch.Tensor], strict: bool = True) -> list[str]:
        """Initialize ``unit_encoder``, ``portal_proj``, ``aug_proj``, ``cond_fuse`` from a surrogate."""
        modules = ("unit_encoder", "portal_proj", "aug_proj", "cond_fuse")
        subset = {k: v for k, v in backbone_state.items() if k.split(".")[0] in modules}
        missing, unexpected = self.load_state_dict(subset, strict=False)
        bad_missing = [m for m in missing if m.split(".")[0] in modules]
        if strict and (bad_missing or unexpected):
            raise RuntimeError(f"backbone mismatch: missing={bad_missing} unexpected={list(unexpected)}")
        return bad_missing

    def param_groups(self, backbone_lr_scale: float = 0.1) -> list[dict]:
        backbone = ("unit_encoder", "portal_proj", "aug_proj", "cond_fuse")
        bb = [p for n, p in self.named_parameters() if n.split(".")[0] in backbone]
        rest = [p for n, p in self.named_parameters() if n.split(".")[0] not in backbone]
        return [{"params": rest}, {"params": bb, "lr_scale": backbone_lr_scale}]


def symlog(x: torch.Tensor) -> torch.Tensor:
    """``sign(x) * log(1 + |x|)``: compresses the heavy-tailed return distribution."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`symlog`."""
    return torch.sign(x) * torch.expm1(x.abs())


def two_hot_encode(x: torch.Tensor, cfg: ModelConfig) -> torch.Tensor:
    """Two-hot encoding of rewards on the 51 symlog bins in ``[value_min, value_max]``."""
    y = symlog(x).clamp(cfg.value_min, cfg.value_max)
    pos = (y - cfg.value_min) / (cfg.value_max - cfg.value_min) * (cfg.value_bins - 1)
    lo = pos.floor().long().clamp(0, cfg.value_bins - 1)
    hi = (lo + 1).clamp(0, cfg.value_bins - 1)
    w_hi = (pos - lo.to(pos.dtype)).clamp(0.0, 1.0)
    out = torch.zeros(*x.shape, cfg.value_bins, device=x.device)
    out.scatter_(-1, lo.unsqueeze(-1), (1.0 - w_hi).unsqueeze(-1).to(out.dtype))
    out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1).to(out.dtype))
    return out
