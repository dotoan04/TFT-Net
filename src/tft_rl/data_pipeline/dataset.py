"""Datasets for the surrogate combat model.

Two sources share one tensor layout (a *lobby* of ``P`` boards):

* **Real lobbies** from ``tft-match-v1`` (final boards of 8 participants, placements known).
  The API stores no hex coordinates, so positions are reconstructed with the range rule:
  melee units (``range <= 1``) go to front rows ``r in {0, 1}``, ranged units to back rows
  ``r in {2, 3}``, spread evenly over the 7 columns.
* **Synthetic anchors** sampled from the patch data for stages 2-5.  Their ranking comes from
  an analytic "effective HP x effective DPS" score which keeps the model discriminative in
  the early game where real final-board data is rare.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np

from tft_rl.constants import (
    COMBAT_STATS,
    D_AUG,
    D_PORTAL,
    D_UNIT_CONT,
    N_AUG_SLOTS,
    N_ITEM_SLOTS,
    POOL_COPIES_BY_COST,
    SHOP_ODDS,
)
from tft_rl.data_pipeline.feature_extractor import FeatureExtractor
from tft_rl.data_pipeline.patch_schema import PatchData
from tft_rl.data_pipeline.riot_crawler import MatchStore

BOARD_KEYS = ("unit_cont", "unit_ids", "item_ids", "mask", "portal", "aug_vec", "aug_mask")
_STAT = {name: i for i, name in enumerate(COMBAT_STATS)}


# --------------------------------------------------------------------------------------
# Board containers
# --------------------------------------------------------------------------------------
@dataclass
class Board:
    """A single board: list of ``(champ_idx, star, item_indices)`` plus team context."""

    units: list[tuple[int, int, list[int]]]
    augment_ids: list[int] = field(default_factory=list)  # -1 for unknown slots
    portal_id: int = 0
    extra_trait_counts: dict[int, int] = field(default_factory=dict)


def empty_board_arrays(n_boards: int, max_units: int) -> dict[str, np.ndarray]:
    return {
        "unit_cont": np.zeros((n_boards, max_units, D_UNIT_CONT), dtype=np.float32),
        "unit_ids": np.zeros((n_boards, max_units), dtype=np.int64),
        "item_ids": np.zeros((n_boards, max_units, N_ITEM_SLOTS), dtype=np.int64),
        "mask": np.zeros((n_boards, max_units), dtype=bool),
        "portal": np.zeros((n_boards, D_PORTAL), dtype=np.float32),
        "aug_vec": np.zeros((n_boards, N_AUG_SLOTS, D_AUG), dtype=np.float32),
        "aug_mask": np.zeros((n_boards, N_AUG_SLOTS), dtype=bool),
    }


def spread_positions(ranges: list[float]) -> list[tuple[int, int]]:
    """Range-rule placement: melee on rows 0-1, ranged on rows 2-3, spread over 7 columns."""
    rows = {0: [], 1: [], 2: [], 3: []}
    for i, rng in enumerate(ranges):
        band = (0, 1) if rng <= 1.0 else (2, 3)
        row = band[0] if len(rows[band[0]]) <= len(rows[band[1]]) else band[1]
        rows[row].append(i)
    pos: list[tuple[int, int]] = [(0, 0)] * len(ranges)
    for row, members in rows.items():
        n = len(members)
        for k, idx in enumerate(members):
            q = min(6, int((k + 0.5) * 7 / max(n, 1)))
            pos[idx] = (q, row)
    return pos


def encode_boards(
    boards: list[Board], patch: PatchData, fx: FeatureExtractor, max_units: int
) -> dict[str, np.ndarray]:
    """Encode a list of boards into the shared numpy layout."""
    out = empty_board_arrays(len(boards), max_units)
    for b, board in enumerate(boards):
        units = board.units[:max_units]
        if not units:
            continue
        champs = [u[0] for u in units]
        _, _, team_bonus = fx.trait_summary(champs, board.extra_trait_counts)
        n = len(units)
        bonus = np.repeat(team_bonus[None], n, axis=0)
        power_mult = np.ones(n, dtype=np.float32)
        for i, (_, _, items) in enumerate(units):
            for it in items:
                if 0 <= it < len(patch.items):
                    bonus[i] += np.asarray(patch.items[it].stat_bonus, dtype=np.float32)
                    power_mult[i] *= patch.items[it].power_mult
        ranges = [patch.champions[c].stats.attack_range for c in champs]
        positions = spread_positions(ranges)
        out["unit_cont"][b, :n] = fx.unit_rows(
            champs, [u[1] for u in units], bonus, [p[0] for p in positions], [p[1] for p in positions],
            [0.0] * n, [0] * n, power_mult,
        )
        for i, (champ, _star, items) in enumerate(units):
            uid, item_ids = fx.unit_ids(champ, items)
            out["unit_ids"][b, i] = uid
            out["item_ids"][b, i] = item_ids
            out["mask"][b, i] = True
        out["portal"][b] = fx.portal_vector(board.portal_id)
        for s in range(N_AUG_SLOTS):
            aug = board.augment_ids[s] if s < len(board.augment_ids) else -1
            if aug >= 0:
                out["aug_vec"][b, s] = fx.augment_row(aug)
                out["aug_mask"][b, s] = True
    return out


# --------------------------------------------------------------------------------------
# Real Riot lobbies
# --------------------------------------------------------------------------------------
@dataclass
class Lobby:
    match_id: str
    game_version: str
    boards: list[Board]           # ordered by placement (index 0 == 1st place)
    placements: list[int]


def match_to_lobby(match: dict[str, Any], patch: PatchData, max_units: int = 12) -> Optional[Lobby]:
    """Convert a raw ``tft-match-v1`` payload into a :class:`Lobby` (None if unusable)."""
    info = match.get("info") or {}
    parts = info.get("participants") or []
    if len(parts) != 8:
        return None
    champ_idx = patch.champion_index()
    item_idx = patch.item_index()
    aug_idx = patch.augment_index()
    name_idx = patch.champion_name_index()
    rows: list[tuple[int, Board]] = []
    for p in parts:
        placement = int(p.get("placement") or 0)
        if not 1 <= placement <= 8:
            return None
        units: list[tuple[int, int, list[int]]] = []
        for u in p.get("units") or []:
            cid = u.get("character_id") or ""
            c = champ_idx.get(cid)
            if c is None:  # some patches ship the display name only
                c = name_idx.get("".join(ch for ch in cid.split("_", 1)[-1].lower() if ch.isalnum()))
            if c is None:
                continue
            tier = min(max(int(u.get("tier") or 1), 1), 3)
            items = [item_idx[n] for n in (u.get("itemNames") or []) if n in item_idx][:N_ITEM_SLOTS]
            units.append((c, tier, items))
        units.sort(key=lambda u: (-u[1], -patch.champions[u[0]].cost))
        raw_augs = p.get("augments")
        augs = [-1] * N_AUG_SLOTS if raw_augs is None else [
            aug_idx.get(a, -1) for a in list(raw_augs)[:N_AUG_SLOTS]
        ] + [-1] * (N_AUG_SLOTS - len(raw_augs or []))
        rows.append((placement, Board(units=units[:max_units], augment_ids=augs)))
    rows.sort(key=lambda r: r[0])
    return Lobby(
        match_id=str((match.get("metadata") or {}).get("match_id", "")),
        game_version=str(info.get("game_version", "")),
        boards=[b for _, b in rows],
        placements=[pl for pl, _ in rows],
    )


def load_lobbies(
    store: MatchStore, patch: PatchData, max_units: int = 12, game_version: str | None = None,
    limit: int | None = None,
) -> list[Lobby]:
    lobbies: list[Lobby] = []
    for match in store.iter_done():
        if game_version and game_version not in str((match.get("info") or {}).get("game_version", "")):
            continue
        lobby = match_to_lobby(match, patch, max_units)
        if lobby is not None:
            lobbies.append(lobby)
            if limit and len(lobbies) >= limit:
                break
    return lobbies


def lobbies_to_arrays(
    lobbies: list[Lobby], patch: PatchData, fx: FeatureExtractor, max_units: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    flat = [b for lob in lobbies for b in lob.boards]
    arrays = encode_boards(flat, patch, fx, max_units)
    placements = np.asarray([lob.placements for lob in lobbies], dtype=np.int64)
    return arrays, placements


# --------------------------------------------------------------------------------------
# Synthetic anchors
# --------------------------------------------------------------------------------------
_STAGE_LEVELS = {2: (4, 5), 3: (6, 7), 4: (7, 8), 5: (8, 9)}
_STAGE_ITEMS = {2: (0, 2), 3: (2, 4), 4: (4, 7), 5: (6, 10)}
_STAR_PROB = {  # P(2-star) by (stage, cost); 3-star is rarer
    2: {1: 0.35, 2: 0.10, 3: 0.0, 4: 0.0, 5: 0.0},
    3: {1: 0.60, 2: 0.35, 3: 0.12, 4: 0.02, 5: 0.0},
    4: {1: 0.70, 2: 0.50, 3: 0.30, 4: 0.08, 5: 0.03},
    5: {1: 0.75, 2: 0.60, 3: 0.40, 4: 0.25, 5: 0.08},
}


class AnchorGenerator:
    """Samples stage 2-5 boards and scores them with effective HP x effective DPS."""

    def __init__(self, patch: PatchData, fx: FeatureExtractor, max_units: int, seed: int = 0) -> None:
        self.patch = patch
        self.fx = fx
        self.max_units = max_units
        self.rng = random.Random(seed)
        self.components = patch.component_ids()
        self.completed = [i for i in patch.completed_ids() if patch.items[i].linked_trait_id is None]
        self.by_cost = {c: patch.champions_of_cost(c) for c in range(1, 6)}
        self.trait_members: dict[int, list[int]] = {}
        for t_idx, t in enumerate(patch.traits):
            members = [i for i, c in enumerate(patch.champions) if t.api_name in c.traits]
            if members:
                self.trait_members[t_idx] = members
        self.n_portals = len(patch.portals)
        self.n_augs = len(patch.augments)

    # -- sampling ------------------------------------------------------------------------
    def _roll_shop(self, level: int, n: int) -> list[int]:
        """Champion ids drawn with the real shop odds / pool sizes of ``level``."""
        odds = SHOP_ODDS[max(1, min(level, 10))]
        out: list[int] = []
        for _ in range(n):
            cost = self.rng.choices([1, 2, 3, 4, 5], weights=odds)[0]
            pool = self.by_cost.get(cost) or list(range(len(self.patch.champions)))
            weights = [POOL_COPIES_BY_COST[self.patch.champions[c].cost] for c in pool]
            out.append(self.rng.choices(pool, weights=weights)[0])
        return out

    def sample_board(self, stage: int | None = None) -> Board:
        rng = self.rng
        stage = stage or rng.choice([2, 3, 4, 5])
        level = rng.choice(_STAGE_LEVELS[stage])
        n_units = level if rng.random() < 0.85 else max(1, level - 1)
        # Trait-coherent composition: anchor on 1-2 random "core" champions.
        cores = rng.sample(range(len(self.patch.champions)), k=2)
        core_traits = [self.fx.trait_lookup[t] for c in cores for t in self.patch.champions[c].traits]
        units: list[tuple[int, int, list[int]]] = []
        for champ in self._roll_shop(level, n_units * 2):
            shares = any(champ in self.trait_members.get(t, []) for t in core_traits)
            if shares or rng.random() < 0.35:
                units.append((champ, 1, []))
            if len(units) >= n_units:
                break
        while len(units) < min(n_units, 3):  # extremely sparse fallback
            units.append((rng.choice(self.by_cost[1]), 1, []))
        # Star-ups (same champion twice -> 2 star, three times -> 3 star).
        merged: dict[int, int] = {}
        for champ, _, _ in units:
            cost = self.patch.champions[champ].cost
            p2 = _STAR_PROB[stage].get(cost, 0.0)
            roll = rng.random()
            star = 3 if roll < p2 * 0.08 and cost <= 3 else (2 if roll < p2 else 1)
            merged[champ] = max(merged.get(champ, 1), star)
        units = [(c, s, []) for c, s in merged.items()]
        n_items = rng.randint(*_STAGE_ITEMS[stage])
        for _ in range(n_items):
            holder = rng.randrange(len(units))
            champ, star, items = units[holder]
            if len(items) >= N_ITEM_SLOTS:
                continue
            if rng.random() < 0.7 and self.completed:
                items = items + [rng.choice(self.completed)]
            elif self.components:
                items = items + [rng.choice(self.components)]
            units[holder] = (champ, star, items)
        augs: list[int] = []
        n_aug = {2: 1, 3: 2, 4: 3, 5: 3}[stage]
        if n_aug and self.n_augs and rng.random() < 0.9:
            augs = [rng.randrange(self.n_augs) for _ in range(n_aug)]
        return Board(units=units, augment_ids=augs, portal_id=rng.randrange(max(self.n_portals, 1)))

    # -- scoring -------------------------------------------------------------------------
    def board_strength(self, board: Board) -> float:
        """Analytic strength: effective HP x effective DPS with traits, stars and position."""
        patch = self.patch
        if not board.units:
            return 1.0
        champs = [u[0] for u in board.units]
        extra: dict[int, int] = {}
        for a in board.augment_ids:
            if a >= 0 and patch.augments[a].linked_trait_id is not None:
                extra[patch.augments[a].linked_trait_id] = (
                    extra.get(patch.augments[a].linked_trait_id, 0) + patch.augments[a].trait_bonus
                )
        _, _, team_bonus = self.fx.trait_summary(champs, extra)
        aug_bonus = np.zeros(len(COMBAT_STATS), dtype=np.float32)
        for a in board.augment_ids:
            if a >= 0:
                aug_bonus += np.asarray(patch.augments[a].combat_stat_deltas, dtype=np.float32)
        positions = spread_positions([patch.champions[c].stats.attack_range for c, _, _ in board.units])
        total = 0.0
        for (champ, star, items), (q, r) in zip(board.units, positions):
            bonus = team_bonus + aug_bonus
            for it in items:
                bonus += np.asarray(patch.items[it].stat_bonus, dtype=np.float32)
            power = self.fx.unit_power(champ, star, items, bonus)
            melee = patch.champions[champ].stats.attack_range <= 1.0
            if melee:
                power *= 1.15 if r <= 1 else 0.70   # frontliners belong in the front
            else:
                power *= 1.10 if r >= 2 else 0.60   # carries belong in the back
            if q in (0, 6):
                power *= 0.97                        # corners are slightly worse for melee AoE
            total += power
        portal = patch.portals[board.portal_id % self.n_portals].vector
        return total * (0.5 + 0.5 * portal[0]) * (1.0 + 0.05 * (portal[1] - 1.0))

    def sample_lobby(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One 8-board lobby; the label is the ranking by analytic strength."""
        stage = self.rng.choice([2, 3, 4, 5])
        boards = [self.sample_board(stage if self.rng.random() < 0.8 else None) for _ in range(8)]
        scores = np.asarray([self.board_strength(b) for b in boards], dtype=np.float64)
        noisy = scores * np.asarray([self.rng.lognormvariate(0.0, 0.03) for _ in range(8)])
        order = np.argsort(-noisy)
        placements = np.empty(8, dtype=np.int64)
        placements[order] = np.arange(1, 9)
        ranked = [boards[i] for i in order]
        # boards are returned best-first, so the placements are simply 1..8
        return encode_boards(ranked, self.patch, self.fx, self.max_units), np.arange(1, 9, dtype=np.int64)

    def sample_pairs(self, n: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        a = [self.sample_board() for _ in range(n)]
        b = [self.sample_board() for _ in range(n)]
        sa = np.asarray([self.board_strength(x) for x in a], dtype=np.float64)
        sb = np.asarray([self.board_strength(x) for x in b], dtype=np.float64)
        z = (sa - sb) / (0.18 * np.maximum(sa, sb))
        prob = 1.0 / (1.0 + np.exp(-z))
        # Surviving fraction of the winner: more lopsided matchups leave more units alive.
        frac = 0.15 + 0.75 / (1.0 + np.exp(-2.5 * (np.abs(z) - 0.6)))
        alive = frac * np.where(sa >= sb, [len(x.units) for x in a], [len(x.units) for x in b])
        return (
            encode_boards(a, self.patch, self.fx, self.max_units),
            encode_boards(b, self.patch, self.fx, self.max_units),
            prob.astype(np.float32),
            alive.astype(np.float32),
        )


def iter_anchor_batches(
    gen: AnchorGenerator, batch_size: int, n_batches: int
) -> Iterator[dict[str, np.ndarray]]:
    for _ in range(n_batches):
        lobbies = [gen.sample_lobby() for _ in range(batch_size)]
        arrays = {k: np.concatenate([lob[0][k] for lob in lobbies]) for k in BOARD_KEYS}
        placements = np.stack([lob[1] for lob in lobbies])
        yield {**arrays, "placements": placements}
