"""Three heuristic opponent archetypes: ``hyper_roll``, ``tempo`` and ``fast8``.

A bot proposes exactly one action per call (the environment calls every opponent once per
agent step).  Every proposal is validated against the bottom-up masks, so a bot can never
emit an illegal action.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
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
    ROLL_COST,
    XP_COST,
)
from tft_rl.data_pipeline.feature_extractor import FeatureExtractor
from tft_rl.data_pipeline.patch_schema import PatchData
from tft_rl.sim.entities import PlayerState, UnitInstance
from tft_rl.sim.masking import (
    DST_OWNED_OFFSET,
    ITEM_OFFSET,
    SHOP_OFFSET,
    ActionMasks,
    is_action_valid,
)

PASS_ACTION = (ACT_PASS, 0, 0)


@dataclass(frozen=True)
class Archetype:
    level_plan: dict[int, int]          # stage -> target level
    buy_max_cost: int                   # highest unit cost bought "on sight"
    roll_floor: int                     # gold kept when rolling
    roll_from_stage: int
    reserve: int                        # gold kept before buying non-core units
    aug_prefs: tuple[str, ...]


ARCHETYPES: dict[str, Archetype] = {
    # Stays low level, rolls hard for 1/2-cost 3-stars.
    "hyper_roll": Archetype({1: 3, 2: 5, 3: 5, 4: 6, 5: 6, 6: 7, 7: 7}, 2, 10, 3, 10,
                            ("econ", "combat_offense")),
    # Levels on curve, rolls excess gold above 50.
    "tempo": Archetype({1: 4, 2: 5, 3: 6, 4: 8, 5: 9, 6: 9, 7: 9}, 4, 50, 4, 50,
                       ("combat_offense", "item")),
    # Greeds interest to rush level 8, then rolls for expensive units.
    "fast8": Archetype({1: 4, 2: 5, 3: 6, 4: 8, 5: 9, 6: 9, 7: 9}, 3, 20, 4, 50,
                       ("econ", "combat_defense")),
}


class BotPolicy:
    """Heuristic policy playing from the perspective of a :class:`PlayerState`."""

    def __init__(self, archetype: str, patch: PatchData, fx: FeatureExtractor, seed: int = 0) -> None:
        if archetype not in ARCHETYPES:
            raise ValueError(f"unknown bot archetype {archetype!r}")
        self.name = archetype
        self.cfg = ARCHETYPES[archetype]
        self.patch = patch
        self.fx = fx
        self.rng = random.Random(seed)
        self._offensive: dict[int, bool] = {}
        self._power: dict[tuple[int, int, int], float] = {}

    # -- helpers -----------------------------------------------------------------------------
    def _unit_power(self, u: UnitInstance) -> float:
        key = (u.champ_idx, u.star, len(u.items))
        val = self._power.get(key)
        if val is None:
            val = self.fx.unit_power(u.champ_idx, u.star, u.items, np.zeros(7, dtype=np.float32))
            self._power[key] = val
        return val

    def _is_offensive(self, item_idx: int) -> bool:
        val = self._offensive.get(item_idx)
        if val is None:
            b = self.patch.items[item_idx].stat_bonus
            val = (b[3] + b[4] + b[5]) > 0
            self._offensive[item_idx] = val
        return val

    def _board_trait_set(self, p: PlayerState) -> set[str]:
        out: set[str] = set()
        for _, u in p.board_units():
            out.update(self.patch.champions[u.champ_idx].traits)
        return out

    # -- decision ----------------------------------------------------------------------------
    def act(self, p: PlayerState, masks: ActionMasks, stage: int) -> tuple[int, int, int]:
        if masks.type_mask[ACT_PICK_AUG[0]] or masks.type_mask[ACT_REROLL_AUG[0]]:
            return self._augment(p, masks)
        for propose in (self._equip, self._field_units, self._level, self._buy, self._roll, self._sell):
            action = propose(p, stage)
            if action is not None and is_action_valid(masks, *action):
                return action
        return PASS_ACTION

    def _augment(self, p: PlayerState, masks: ActionMasks) -> tuple[int, int, int]:
        scores = []
        for k in range(3):
            aug = p.aug_options[k]
            if aug < 0:
                scores.append(-1.0)
                continue
            a = self.patch.augments[aug]
            score = 0.5 * a.tier
            if any(c in self.cfg.aug_prefs for c in a.categories):
                score += 2.0
            if a.linked_trait_id is not None and self.patch.traits[a.linked_trait_id].api_name in self._board_trait_set(p):
                score += 1.5
            scores.append(score + 0.05 * self.rng.random())
        if max(scores) < 1.0:  # nothing attractive: reroll the worst slot once
            for k in range(3):
                if masks.type_mask[ACT_REROLL_AUG[k]] and scores[k] >= 0:
                    return ACT_REROLL_AUG[k], 0, 0
        k = int(np.argmax(scores))
        return ACT_PICK_AUG[k], 0, 0

    def _equip(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        for j, item in enumerate(p.item_bench):
            if item < 0:
                continue
            holder = self._find_holder(p, item)
            if holder is None:
                continue
            owned_idx = next(i for i, u in enumerate(p.owned_units_ordered()) if u is holder)
            return ACT_EQUIP, ITEM_OFFSET + j, DST_OWNED_OFFSET + owned_idx
        return None

    def _find_holder(self, p: PlayerState, item: int) -> Optional[UnitInstance]:
        units = [u for _, u in p.board_units() if u.has_item_space()]
        if not units:
            units = [u for u in p.all_units() if u.has_item_space()]
        if not units:
            return None
        offensive = self._is_offensive(item)
        ranged = [u for u in units if self.patch.champions[u.champ_idx].stats.attack_range > 1.0]
        pool = ranged if offensive and ranged else units
        if offensive:
            return max(pool, key=lambda u: (u.star, self.patch.champions[u.champ_idx].cost))
        return max(pool, key=lambda u: self.patch.champions[u.champ_idx].stats.hp * u.star)

    def _field_units(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        bench = p.bench_units()
        if not bench or p.over_cap:
            return None
        best_pos, best = max(bench, key=lambda bu: self._unit_power(bu[1]))
        owned_idx = next(i for i, u in enumerate(p.owned_units_ordered()) if u is best)
        if p.board_count < p.level:
            back = self.patch.champions[best.champ_idx].stats.attack_range > 1.0
            hex_idx = p.first_free_hex(back_rows=back)
            if hex_idx < 0:
                return None
            return ACT_MOVE, owned_idx, hex_idx
        board = p.board_units()
        weak_pos, weak = min(board, key=lambda bu: self._unit_power(bu[1]))
        if self._unit_power(best) > 1.25 * self._unit_power(weak):
            return ACT_MOVE, owned_idx, weak_pos
        return None

    def _level(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        target = self.cfg.level_plan.get(stage, 9)
        if p.level < target and p.gold >= XP_COST + 2:
            return ACT_LEVEL, 0, 0
        return None

    def _buy_score(self, p: PlayerState, champ_idx: int, cost: int) -> float:
        champ = self.patch.champions[champ_idx]
        if p.owned_copies(champ_idx) >= 1:
            return 3.0 + 0.1 * champ.cost          # working toward an upgrade
        if any(t in self._board_trait_set(p) for t in champ.traits):
            return 2.0
        if champ.cost <= self.cfg.buy_max_cost:
            return 1.0
        return 0.0

    def _buy(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        reserve = self.cfg.reserve if p.level >= self.cfg.level_plan.get(stage, 9) else 0
        best: Optional[tuple[float, int]] = None
        for s, slot in enumerate(p.shop):
            if slot.empty:
                continue
            score = self._buy_score(p, slot.champ_idx, slot.cost)
            if score <= 0 or p.gold - slot.cost < (0 if score >= 2 else reserve):
                continue
            score += 0.01 * self.rng.random()
            if best is None or score > best[0]:
                best = (score, s)
        if best is None:
            return None
        return ACT_BUY, SHOP_OFFSET + best[1], 0

    def _roll(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        if p.gold < ROLL_COST or stage < self.cfg.roll_from_stage:
            return None
        floor = self.cfg.roll_floor
        if self.name == "hyper_roll":
            hunting = any(u.star < 3 and self.patch.champions[u.champ_idx].cost <= 2 and p.owned_copies(u.champ_idx) >= 2
                          for u in p.all_units())
            if hunting and p.gold > floor:
                return ACT_ROLL, 0, 0
            return None
        target = self.cfg.level_plan.get(stage, 9)
        if p.level < target:
            return None
        if p.gold > max(floor, 50):  # roll the excess above the interest cap
            return ACT_ROLL, 0, 0
        if self.name == "fast8" and p.level >= 8 and p.gold > 30:
            return ACT_ROLL, 0, 0
        return None

    def _sell(self, p: PlayerState, stage: int) -> Optional[tuple[int, int, int]]:
        if p.bench_free > 0:
            return None
        owned = p.owned_units_ordered()
        candidates = [
            (self.patch.champions[u.champ_idx].cost, u.star, i) for i, u in enumerate(owned)
            if i >= p.board_count and p.owned_copies(u.champ_idx) == 1
        ]
        if not candidates:
            return None
        _, _, idx = min(candidates)
        return ACT_SELL, idx, 0


def make_bot(archetype: str, patch: PatchData, fx: FeatureExtractor, seed: int = 0) -> BotPolicy:
    return BotPolicy(archetype, patch, fx, seed)
