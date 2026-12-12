"""Bottom-up hierarchical action masking.

Masks are computed from the most specific head upwards: first which destinations are legal
for every source (``dst[src, dst]``), then which sources are legal (``src[type, src]``), and
finally an action type is legal only if at least one legal source / destination exists.
With these masks every sampled action is guaranteed to be executable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from tft_rl.constants import (
    ACT_BUY,
    ACT_EQUIP,
    ACT_LEVEL,
    ACT_MOVE,
    ACT_PASS,
    ACT_PICK_AUG,
    ACT_REROLL_AUG,
    ACT_ROLL,
    ACT_SELL,
    NUM_ACT_TYPES,
    NUM_HEXES,
    ROLL_COST,
    XP_COST,
)
from tft_rl.models.tft_net import N_DST, N_SRC

MAX_LEVEL = 10
BENCH_SIZE = 9
SHOP_OFFSET = 20          # src indices 20..24 -> shop slots
ITEM_OFFSET = 25          # src indices 25..34 -> item bench slots
OWNED_OFFSET = 0          # src indices 0..19 -> owned units
DST_BENCH = NUM_HEXES     # dst index 28 -> "move to bench"
DST_OWNED_OFFSET = NUM_HEXES + 1   # dst indices 29..48 -> owned units (EQUIP targets)
MAX_OWNED = 20            # unit tokens tracked by the policy (bench 9 + up to level 10 board)


@dataclass
class UnitView:
    champ_idx: int
    star: int
    n_items: int
    on_board: bool


@dataclass
class ShopView:
    champ_idx: int
    cost: int


@dataclass
class MaskView:
    """Everything the mask function needs to know about one player."""

    gold: int
    level: int
    units: list[UnitView]                      # board units first (hex order), then bench
    bench_free: int
    shop: list[ShopView]                       # length 5, champ_idx -1 == empty
    item_bench: list[int]                      # length 10, -1 == empty
    in_augment_phase: bool = False
    aug_options: list[int] = field(default_factory=lambda: [-1, -1, -1])
    aug_reroll_used: list[bool] = field(default_factory=lambda: [False, False, False])
    can_act: bool = True                       # False once the player has passed this phase
    #: Occupied flag of each of the 28 hexes.  At a full board a bench unit may only swap
    #: with an occupied hex; without this field it cannot enter the board at all then.
    board_hexes: Optional[list[bool]] = None

    @property
    def board_count(self) -> int:
        return sum(1 for u in self.units if u.on_board)

    @property
    def over_cap(self) -> bool:
        return self.board_count > self.level


@dataclass
class ActionMasks:
    type_mask: np.ndarray   # [13] bool
    src_mask: np.ndarray    # [13, 35] bool
    dst_mask: np.ndarray    # [35, 49] bool

    def src_for(self, a_type: int) -> np.ndarray:
        return self.src_mask[a_type]

    def dst_for(self, src: int) -> np.ndarray:
        return self.dst_mask[src]


def compute_masks(view: MaskView) -> ActionMasks:
    type_mask = np.zeros(NUM_ACT_TYPES, dtype=bool)
    src_mask = np.zeros((NUM_ACT_TYPES, N_SRC), dtype=bool)
    dst_mask = np.zeros((N_SRC, N_DST), dtype=bool)
    n_units = min(len(view.units), 20)

    if view.in_augment_phase:
        for k in range(3):
            if k < len(view.aug_options) and view.aug_options[k] >= 0:
                type_mask[ACT_PICK_AUG[k]] = True
                if not view.aug_reroll_used[k]:
                    type_mask[ACT_REROLL_AUG[k]] = True
        return ActionMasks(type_mask, src_mask, dst_mask)

    if not view.can_act:
        type_mask[ACT_PASS] = True
        return ActionMasks(type_mask, src_mask, dst_mask)

    # --- head 3: destinations -------------------------------------------------------------
    over_cap = view.over_cap
    for i in range(n_units):
        u = view.units[i]
        if u.on_board:
            if not over_cap:
                dst_mask[i, :NUM_HEXES] = True
            if view.bench_free > 0:
                dst_mask[i, DST_BENCH] = True
        elif view.board_count < view.level:
            dst_mask[i, :NUM_HEXES] = True               # empty hex = move, occupied hex = swap
        elif not over_cap and view.board_hexes is not None:
            # full board: only a swap keeps the unit count at the level cap
            dst_mask[i, :NUM_HEXES] = np.asarray(view.board_hexes[:NUM_HEXES], dtype=bool)

    # --- head 2: sources --------------------------------------------------------------------
    move_ok = dst_mask[:n_units].any(axis=1)
    src_mask[ACT_MOVE, :n_units] = move_ok
    src_mask[ACT_SELL, :n_units] = True
    has_item_target = any(u.n_items < 3 for u in view.units[:n_units])
    for j in range(10):
        if j < len(view.item_bench) and view.item_bench[j] >= 0:
            if has_item_target:
                src_mask[ACT_EQUIP, ITEM_OFFSET + j] = True
                for i in range(n_units):
                    if view.units[i].n_items < 3:
                        dst_mask[ITEM_OFFSET + j, DST_OWNED_OFFSET + i] = True
    would_merge_cache: dict[int, bool] = {}
    for s, slot in enumerate(view.shop[:5]):
        if slot.champ_idx < 0 or view.gold < slot.cost or len(view.units) >= MAX_OWNED:
            continue
        if view.bench_free > 0 or _would_merge(view, slot.champ_idx, would_merge_cache):
            src_mask[ACT_BUY, SHOP_OFFSET + s] = True

    # --- head 1: types -----------------------------------------------------------------------
    type_mask[ACT_PASS] = True
    type_mask[ACT_LEVEL] = view.gold >= XP_COST and view.level < MAX_LEVEL
    type_mask[ACT_ROLL] = view.gold >= ROLL_COST
    type_mask[ACT_BUY] = src_mask[ACT_BUY].any()
    type_mask[ACT_SELL] = n_units > 0
    type_mask[ACT_MOVE] = src_mask[ACT_MOVE].any()
    type_mask[ACT_EQUIP] = src_mask[ACT_EQUIP].any()
    return ActionMasks(type_mask, src_mask, dst_mask)


def _would_merge(view: MaskView, champ_idx: int, cache: dict[int, bool]) -> bool:
    """Buying ``champ_idx`` would immediately upgrade (2 one-star copies are owned)."""
    if champ_idx not in cache:
        cache[champ_idx] = sum(1 for u in view.units if u.champ_idx == champ_idx and u.star == 1) >= 2
    return cache[champ_idx]


def is_action_valid(masks: ActionMasks, a_type: int, src: int, dst: int) -> bool:
    if not masks.type_mask[a_type]:
        return False
    if a_type in (ACT_BUY, ACT_SELL, ACT_MOVE, ACT_EQUIP):
        if not (0 <= src < N_SRC) or not masks.src_mask[a_type, src]:
            return False
    if a_type in (ACT_MOVE, ACT_EQUIP):
        if not (0 <= dst < N_DST) or not masks.dst_mask[src, dst]:
            return False
    return True
