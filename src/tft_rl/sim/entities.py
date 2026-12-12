"""Lightweight game entities of the Micro-TFT simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

from tft_rl.constants import (
    BENCH_SIZE,
    MAX_LEVEL,
    N_ITEM_SLOTS,
    NUM_HEXES,
    POOL_COPIES_BY_COST,
    XP_TO_NEXT,
)


@dataclass(eq=False)
class UnitInstance:
    """One owned champion instance (a 2-star unit counts as 3 pool copies)."""

    champ_idx: int
    star: int = 1
    items: list[int] = field(default_factory=list)  # item indices, max 3
    uid: int = -1

    @property
    def copies(self) -> int:
        return 3 ** (self.star - 1)

    def has_item_space(self) -> bool:
        return len(self.items) < N_ITEM_SLOTS

    def clone(self) -> "UnitInstance":
        return UnitInstance(self.champ_idx, self.star, list(self.items), self.uid)


@dataclass
class ShopSlot:
    champ_idx: int = -1     # -1 == empty
    cost: int = 0

    @property
    def empty(self) -> bool:
        return self.champ_idx < 0


class PlayerState:
    """Complete state of one of the 8 players in a lobby."""

    def __init__(self, player_id: int, hp: float = 100.0) -> None:
        self.player_id = player_id
        self.hp = float(hp)
        self.gold = 0
        self.level = 1
        self.xp = 0
        self.streak = 0                     # >0 win streak, <0 loss streak
        self.board: list[Optional[UnitInstance]] = [None] * NUM_HEXES
        self.bench: list[Optional[UnitInstance]] = [None] * BENCH_SIZE
        self.shop: list[ShopSlot] = [ShopSlot() for _ in range(5)]
        self.item_bench: list[int] = [-1] * 10
        self.augments: list[int] = []            # chosen augment indices
        self.aug_options: list[int] = [-1, -1, -1]
        self.aug_reroll_used: list[bool] = [False, False, False]
        self.alive = True
        self.placement: Optional[int] = None
        self.last_result_win: Optional[bool] = None
        self.extra_traits: dict[int, int] = {}   # trait index -> bonus count (emblems)
        self.rounds_survived = 0

    # -- unit access -------------------------------------------------------------------------
    def board_units(self) -> list[tuple[int, UnitInstance]]:
        return [(i, u) for i, u in enumerate(self.board) if u is not None]

    def bench_units(self) -> list[tuple[int, UnitInstance]]:
        return [(i, u) for i, u in enumerate(self.bench) if u is not None]

    def all_units(self) -> list[UnitInstance]:
        return [u for _, u in self.board_units()] + [u for _, u in self.bench_units()]

    def iter_units(self) -> Iterator[UnitInstance]:
        for u in self.board:
            if u is not None:
                yield u
        for u in self.bench:
            if u is not None:
                yield u

    @property
    def board_count(self) -> int:
        return sum(1 for u in self.board if u is not None)

    @property
    def bench_free(self) -> int:
        return sum(1 for u in self.bench if u is None)

    @property
    def over_cap(self) -> bool:
        return self.board_count > self.level

    def owned_copies(self, champ_idx: int, star: int | None = None) -> int:
        return sum(
            1 for u in self.iter_units()
            if u.champ_idx == champ_idx and (star is None or u.star == star)
        )

    def first_free_bench(self) -> int:
        for i, u in enumerate(self.bench):
            if u is None:
                return i
        return -1

    def first_free_hex(self, back_rows: bool) -> int:
        rows = (2, 3) if back_rows else (0, 1)
        for r in rows:
            for q in range(7):
                if self.board[r * 7 + q] is None:
                    return r * 7 + q
        for i, u in enumerate(self.board):
            if u is None:
                return i
        return -1

    def unit_by_index(self, owned_idx: int) -> Optional[UnitInstance]:
        """Owned index used by the policy: board units (hex order) first, then bench units."""
        units = self.owned_units_ordered()
        return units[owned_idx] if 0 <= owned_idx < len(units) else None

    def owned_units_ordered(self) -> list[UnitInstance]:
        return self.all_units()

    def owned_location(self, owned_idx: int) -> tuple[bool, int]:
        """Returns ``(on_board, position)`` of the ``owned_idx``-th unit."""
        n_board = self.board_count
        if owned_idx < n_board:
            return True, self.board_units()[owned_idx][0]
        bench_pos = self.bench_units()[owned_idx - n_board][0]
        return False, bench_pos

    def n_owned(self) -> int:
        return self.board_count + len(self.bench_units())

    # -- economy ------------------------------------------------------------------------------
    @property
    def interest(self) -> int:
        return min(self.gold // 10, 5)

    def xp_to_next(self) -> int:
        return XP_TO_NEXT.get(self.level, 999)

    def can_level(self) -> bool:
        return self.level < MAX_LEVEL

    def add_xp(self, amount: int) -> int:
        """Adds XP and returns the number of levels gained."""
        gained = 0
        self.xp += amount
        while self.level < MAX_LEVEL and self.xp >= self.xp_to_next():
            self.xp -= self.xp_to_next()
            self.level += 1
            gained += 1
        if self.level >= MAX_LEVEL:
            self.xp = 0
        return gained

    def item_count(self) -> int:
        return sum(1 for it in self.item_bench if it >= 0)

    def avg_star(self) -> float:
        units = self.all_units()
        return sum(u.star for u in units) / len(units) if units else 0.0


def pool_size(cost: int) -> int:
    return POOL_COPIES_BY_COST[cost]
