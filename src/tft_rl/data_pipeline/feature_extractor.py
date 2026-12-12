"""Converts a board state into the patch-invariant tensor schema used by every model.

All tensors are float32 except the ID tensors (``unit_ids`` / ``item_ids``) which are
integer class indices where 0 is always the padding / empty slot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tft_rl.constants import (
    AUG_CATS,
    COMBAT_STATS,
    D_AUG,
    D_GLOBAL,
    D_OPP,
    D_PORTAL,
    D_SHOP_EXTRA,
    D_UNIT_CONT,
    DMG_TYPES,
    N_AUG_SLOTS,
    N_ITEM_SLOTS,
    ROLE_TYPES,
    TARGET_TYPES,
)
from tft_rl.config import ModelConfig
from tft_rl.data_pipeline.patch_schema import AugmentDef, PatchData

_STAT = {name: i for i, name in enumerate(COMBAT_STATS)}
_DMG = {name: i for i, name in enumerate(DMG_TYPES)}
_TGT = {name: i for i, name in enumerate(TARGET_TYPES)}
_ROLE = {name: i for i, name in enumerate(ROLE_TYPES)}
_CAT = {name: i for i, name in enumerate(AUG_CATS)}

# Normalizers of the 9 raw stat channels.
_STAT_SCALE = np.array([3000.0, 200.0, 200.0, 200.0, 2.0, 5.0, 150.0, 150.0, 1.0], dtype=np.float32)


@dataclass
class ObsBatch:
    """Container for a single observation (all numpy)."""

    unit_cont: np.ndarray      # [N, 32]
    unit_ids: np.ndarray       # [N]
    item_ids: np.ndarray       # [N, 3]
    owned_mask: np.ndarray     # [N]
    shop_cont: np.ndarray      # [5, 32]
    shop_ids: np.ndarray       # [5]
    shop_extra: np.ndarray     # [5, 4]
    shop_mask: np.ndarray      # [5]
    item_bench: np.ndarray     # [10]
    item_mask: np.ndarray      # [10]
    portal: np.ndarray         # [11]
    aug_vec: np.ndarray        # [3, 16]
    aug_mask: np.ndarray       # [3]
    global_vec: np.ndarray     # [12]
    opp: np.ndarray            # [7, 12]

    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self.__dict__)


#: name -> shape of every tensor of the schema (batch dimension excluded).
OBS_SHAPES: dict[str, tuple[int, ...]] = {
    "unit_cont": (20, D_UNIT_CONT),
    "unit_ids": (20,),
    "item_ids": (20, N_ITEM_SLOTS),
    "owned_mask": (20,),
    "shop_cont": (5, D_UNIT_CONT),
    "shop_ids": (5,),
    "shop_extra": (5, D_SHOP_EXTRA),
    "shop_mask": (5,),
    "item_bench": (10,),
    "item_mask": (10,),
    "portal": (D_PORTAL,),
    "aug_vec": (N_AUG_SLOTS, D_AUG),
    "aug_mask": (N_AUG_SLOTS,),
    "global_vec": (D_GLOBAL,),
    "opp": (7, D_OPP),
}
OBS_DIM = int(sum(int(np.prod(shape)) for shape in OBS_SHAPES.values()))


def empty_obs() -> ObsBatch:
    return ObsBatch(**{k: np.zeros(s, dtype=np.float32) for k, s in OBS_SHAPES.items()})


def flatten_obs(obs: ObsBatch | dict[str, np.ndarray]) -> np.ndarray:
    """Flatten an observation into one float32 vector of size :data:`OBS_DIM`."""
    d = obs.as_dict() if isinstance(obs, ObsBatch) else obs
    return np.concatenate([np.asarray(d[k], dtype=np.float32).reshape(-1) for k in OBS_SHAPES])


def unflatten_obs(flat: np.ndarray) -> dict[str, np.ndarray]:
    """Inverse of :func:`flatten_obs` (works on the last dimension of any batch shape)."""
    out: dict[str, np.ndarray] = {}
    offset = 0
    for name, shape in OBS_SHAPES.items():
        size = int(np.prod(shape))
        out[name] = flat[..., offset:offset + size].reshape(*flat.shape[:-1], *shape)
        offset += size
    return out


def stack_obs(obs_list: list[ObsBatch]) -> ObsBatch:
    return ObsBatch(**{
        k: np.stack([getattr(o, k) for o in obs_list]).astype(np.float32) for k in OBS_SHAPES
    })


class FeatureExtractor:
    """Stateless-per-patch helper that turns entities into schema tensors."""

    def __init__(self, patch: PatchData, model: ModelConfig | None = None) -> None:
        self.patch = patch
        n_owned = model.max_owned_units if model else 20
        if n_owned != OBS_SHAPES["unit_cont"][0]:
            raise ValueError("max_owned_units must be 20 for the fixed tensor schema")
        self.n_owned = n_owned
        # per (champion, star) lookup tables so that unit rows are pure gathers
        n_c, n_s = len(patch.champions), 3
        self.base9 = np.zeros((n_c, n_s, 9), dtype=np.float32)        # raw stat values
        self.profile = np.zeros((n_c, 14), dtype=np.float32)
        self.power = np.zeros((n_c, n_s), dtype=np.float32)
        self.cc = np.zeros(n_c, dtype=np.float32)
        self.shield = np.zeros(n_c, dtype=np.float32)
        self.cost = np.zeros(n_c, dtype=np.float32)
        for ci, champ in enumerate(patch.champions):
            ab = champ.ability
            self.profile[ci, _DMG[ab.damage_type]] = 1.0
            self.profile[ci, 4 + _TGT[ab.targeting]] = 1.0
            for role in ab.roles:
                self.profile[ci, 8 + _ROLE[role]] = 1.0
            self.cc[ci] = min(champ.ability.cc_duration / 3.0, 2.0)
            self.shield[ci] = min(champ.ability.shield_or_heal_ratio, 3.0)
            self.cost[ci] = champ.cost / 5.0
            for star in (1, 2, 3):
                s = champ.stats_for_star(star)
                self.base9[ci, star - 1] = [s["hp"], s["armor"], s["mr"], s["ad"], s["as"], s["range"],
                                            s["mana_start"], s["mana_max"], s["crit"]]
                self.power[ci, star - 1] = max(champ.power_for_star(star), 0.0)
        self._portal_cache: dict[int, np.ndarray] = {}
        self._trait_bonus = [np.asarray(t.bonus, dtype=np.float32) for t in patch.traits]
        self._champ_traits = [
            np.asarray([self.trait_lookup[t] for t in c.traits if t in self.trait_lookup], dtype=np.int64)
            for c in patch.champions
        ]

    # -- units -----------------------------------------------------------------------
    def _champ_static(self, champ_idx: int, star: int) -> np.ndarray:
        return np.concatenate([self.base9[champ_idx, star - 1] / _STAT_SCALE, self.profile[champ_idx]])

    def unit_rows(
        self,
        champs: np.ndarray | list[int],
        stars: np.ndarray | list[int],
        bonus: np.ndarray,
        q: np.ndarray | list[int],
        r: np.ndarray | list[int],
        max_trait_ratio: np.ndarray | list[float],
        active_trait_cnt: np.ndarray | list[int],
        power_mult: np.ndarray | list[float],
    ) -> np.ndarray:
        """Vectorized ``unit_row`` for ``N`` units -> ``[N, 32]``.

        ``bonus`` is ``[N, 7]`` flat additive bonus on the ``COMBAT_STATS`` channels
        (items + traits + augments). ``q`` / ``r`` are -1 for bench units.
        """
        champs = np.asarray(champs, dtype=np.int64)
        stars = np.asarray(stars, dtype=np.int64)
        bonus = np.asarray(bonus, dtype=np.float32).reshape(len(champs), len(COMBAT_STATS))
        n = len(champs)
        raw = self.base9[champs, stars - 1]                       # [N, 9]
        # item / trait / augment bonus on: hp, armor, mr, ad, as, crit, mana
        raw[:, 0] += bonus[:, _STAT["hp"]]
        raw[:, 1] += bonus[:, _STAT["armor"]]
        raw[:, 2] += bonus[:, _STAT["mr"]]
        raw[:, 3] += bonus[:, _STAT["ad"]]
        raw[:, 4] += bonus[:, _STAT["as"]]
        raw[:, 6] += bonus[:, _STAT["mana"]]
        raw[:, 8] += bonus[:, _STAT["crit"]]
        stats = raw / _STAT_SCALE
        stats[:, 0] = np.maximum(raw[:, 0], 1.0) / 3000.0
        stats[:, 1:4] = np.maximum(raw[:, 1:4], 0.0) / np.array([200.0, 200.0, 200.0], dtype=np.float32)
        stats[:, 4] = np.maximum(raw[:, 4], 0.1) / 2.0
        stats[:, 7] = np.maximum(raw[:, 7], 0.0) / 150.0
        stats[:, 8] = np.clip(raw[:, 8], 0.0, 1.0)
        power = self.power[champs, stars - 1] * np.asarray(power_mult, dtype=np.float32)
        ext = np.empty((n, 9), dtype=np.float32)
        ext[:, 0] = np.log1p(np.maximum(power, 0.0)) / 10.0
        ext[:, 1] = self.cc[champs]
        ext[:, 2] = self.shield[champs]
        q_arr = np.asarray(q, dtype=np.float32)
        r_arr = np.asarray(r, dtype=np.float32)
        ext[:, 3] = np.where(q_arr >= 0, q_arr / 6.0, -1.0)
        ext[:, 4] = np.where(r_arr >= 0, r_arr / 3.0, -1.0)
        ext[:, 5] = stars / 3.0
        ext[:, 6] = self.cost[champs]
        ext[:, 7] = np.clip(np.asarray(max_trait_ratio, dtype=np.float32), 0.0, 1.0)
        ext[:, 8] = np.minimum(np.asarray(active_trait_cnt, dtype=np.float32) / 3.0, 2.0)
        return np.concatenate([stats, self.profile[champs], ext], axis=1).astype(np.float32)

    def unit_row(
        self,
        champ_idx: int,
        star: int,
        item_ids: list[int] | np.ndarray,
        stat_bonus: np.ndarray | list[float],
        q: int = -1,
        r: int = -1,
        max_trait_ratio: float = 0.0,
        active_trait_cnt: int = 0,
        power_mult: float = 1.0,
    ) -> np.ndarray:
        """Build one ``unit_cont`` row of 32 features (see :meth:`unit_rows`)."""
        return self.unit_rows(
            [champ_idx], [star], np.asarray(stat_bonus, dtype=np.float32)[None], [q], [r],
            [max_trait_ratio], [active_trait_cnt], [power_mult],
        )[0]

    def unit_ids(self, champ_idx: int, item_ids: list[int] | np.ndarray) -> tuple[int, np.ndarray]:
        items = np.zeros(N_ITEM_SLOTS, dtype=np.int64)
        for slot, it in enumerate(list(item_ids)[:N_ITEM_SLOTS]):
            items[slot] = int(it) + 1 if it is not None and int(it) >= 0 else 0
        return champ_idx + 1, items

    def unit_power(self, champ_idx: int, star: int, items: list[int], stat_bonus: np.ndarray) -> float:
        """Scalar strength estimate (effective HP x effective DPS style) for one unit."""
        champ = self.patch.champions[champ_idx]
        s = champ.stats_for_star(star)
        b = np.asarray(stat_bonus, dtype=np.float32)
        hp = (s["hp"] + b[_STAT["hp"]]) * (1.0 + (s["armor"] + b[_STAT["armor"]]) / 100.0) * 0.5
        hp += (s["hp"] + b[_STAT["hp"]]) * (1.0 + (s["mr"] + b[_STAT["mr"]]) / 100.0) * 0.5
        dps = (s["ad"] + b[_STAT["ad"]]) * (s["as"] + b[_STAT["as"]]) * (1.0 + s["crit"])
        ability = champ.power_for_star(star) * 2.5
        for it in items:
            if it >= 0:
                ability *= self.patch.items[it].power_mult
                dps *= self.patch.items[it].power_mult
        heal = champ.ability.shield_or_heal_ratio * s["hp"] * 0.5
        cc = champ.ability.cc_duration * 40.0
        return float(hp * 0.35 + (dps + ability) * 8.0 + heal + cc)

    # -- traits ------------------------------------------------------------------------
    @property
    def trait_lookup(self) -> dict[str, int]:
        cached = getattr(self, "trait_lookup_cache", None)
        if cached is None:
            cached = {t.api_name: i for i, t in enumerate(self.patch.traits)}
            self.trait_lookup_cache = cached
        return cached

    def trait_summary(
        self, board_champs: list[int], extra_trait_counts: dict[int, int] | None = None
    ) -> tuple[float, int, np.ndarray]:
        """Summarize the active traits of a board.

        Returns ``(max_trait_ratio, active_trait_cnt, team_bonus7)`` where the team bonus is
        the stat row of the highest reached breakpoint of every active trait.
        """
        counts: dict[int, int] = {}
        for c in board_champs:
            for t_idx in self._champ_traits[c]:
                counts[int(t_idx)] = counts.get(int(t_idx), 0) + 1
        for t_idx, extra in (extra_trait_counts or {}).items():
            if extra > 0:
                counts[t_idx] = counts.get(t_idx, 0) + int(extra)
        best_ratio = 0.0
        active = 0
        bonus = np.zeros(len(COMBAT_STATS), dtype=np.float32)
        for t_idx, count in counts.items():
            if count <= 0:
                continue
            bps = self.patch.traits[t_idx].breakpoints
            reached = sum(1 for bp in bps if count >= bp)
            if reached == 0:
                best_ratio = max(best_ratio, count / max(bps[0] if bps else 1, 1))
                continue
            active += 1
            bonus += self._trait_bonus[t_idx][reached - 1]
            if reached < len(bps):
                best_ratio = max(best_ratio, count / bps[reached])
            else:
                best_ratio = max(best_ratio, 1.0)
        return best_ratio, active, bonus

    def trait_match_ratio(self, champ_idx: int, board_champs: list[int]) -> float:
        """Fraction of a (shop) champion's traits already present on the board."""
        traits = self._champ_traits[champ_idx]
        if traits.size == 0:
            return 0.0
        present: set[int] = set()
        for c in board_champs:
            present.update(int(t) for t in self._champ_traits[c])
        return float(sum(1 for t in traits if int(t) in present)) / traits.size

    # -- augments / portals --------------------------------------------------------------
    def augment_row(self, aug_idx: int, trait_match_ratio: float = 0.0) -> np.ndarray:
        row = np.zeros(D_AUG, dtype=np.float32)
        if aug_idx < 0 or aug_idx >= len(self.patch.augments):
            return row
        aug: AugmentDef = self.patch.augments[aug_idx]
        row[0] = aug.tier / 3.0
        for c in aug.categories:
            row[1 + _CAT[c]] = 1.0
        row[7:14] = np.asarray(aug.combat_stat_deltas, dtype=np.float32)
        row[14] = aug.econ_gold_est / 30.0
        row[15] = float(np.clip(trait_match_ratio, 0.0, 1.0))
        return np.nan_to_num(row)

    def augment_vector(self, aug_idx: int) -> np.ndarray:
        """Tier + categories + 7 stat deltas (the augment's own 14-dim signature)."""
        row = self.augment_row(aug_idx)
        return row

    def portal_vector(self, portal_idx: int) -> np.ndarray:
        cached = self._portal_cache.get(portal_idx)
        if cached is None:
            portal = self.patch.portals[portal_idx % len(self.patch.portals)]
            cached = np.nan_to_num(np.asarray(portal.vector, dtype=np.float32))
            self._portal_cache[portal_idx] = cached
        return cached.copy()

    # -- global / opponent / shop ---------------------------------------------------------
    @staticmethod
    def global_vector(
        stage: int, round_in_stage: int, hp: float, gold: float, level: int, xp: int,
        streak: int, board_count: int, in_augment_phase: bool, alive_count: int,
    ) -> np.ndarray:
        interest = min(int(gold) // 10, 5)
        xp_need = max(1, _xp_to_next(level))
        v = np.array([
            stage / 7.0,
            round_in_stage / 6.0,
            np.clip(hp, 0.0, 100.0) / 100.0,
            np.clip(gold, 0.0, 200.0) / 100.0,
            interest / 5.0,
            level / 10.0,
            np.clip(xp / xp_need, 0.0, 1.0),
            np.clip(streak, -8.0, 8.0) / 8.0,
            min(board_count, 12) / 10.0,
            level / 10.0,  # max board cap == level
            1.0 if in_augment_phase else 0.0,
            alive_count / 8.0,
        ], dtype=np.float32)
        return v

    @staticmethod
    def opponent_vector(
        hp: float, gold_est: float, level: int, streak: int, strength: float, contested: float,
        alive: bool, is_next: bool, board_count: int, total_items: int, avg_star: float,
        augment_count: int,
    ) -> np.ndarray:
        return np.array([
            np.clip(hp, 0.0, 100.0) / 100.0,
            np.clip(gold_est, 0.0, 200.0) / 100.0,
            level / 10.0,
            np.clip(streak, -8.0, 8.0) / 8.0,
            min(math.log1p(max(strength, 0.0)) / 12.0, 2.0),
            float(np.clip(contested, 0.0, 1.0)),
            1.0 if alive else 0.0,
            1.0 if is_next else 0.0,
            min(board_count, 12) / 10.0,
            min(total_items, 18) / 9.0,
            min(avg_star, 3.0) / 3.0,
            min(augment_count, 3) / 3.0,
        ], dtype=np.float32)

    @staticmethod
    def shop_extra_vector(cost: int, owned_copies: int, trait_synergy: float, can_afford: bool) -> np.ndarray:
        return np.array([
            cost / 5.0, min(owned_copies, 9) / 9.0, float(np.clip(trait_synergy, 0.0, 1.0)),
            1.0 if can_afford else 0.0,
        ], dtype=np.float32)

    def shop_rows(self, champs: list[int], bonus: np.ndarray | None = None) -> np.ndarray:
        """Feature rows of shop units (1 star, no items, not on the board)."""
        n = len(champs)
        bonus = np.zeros((n, len(COMBAT_STATS)), dtype=np.float32) if bonus is None else bonus
        return self.unit_rows(champs, [1] * n, bonus, [-1] * n, [-1] * n, [0.0] * n, [0] * n, [1.0] * n)


def _xp_to_next(level: int) -> int:
    from tft_rl.constants import XP_TO_NEXT

    return XP_TO_NEXT.get(int(level), 999)


def sanitize(obs: ObsBatch) -> ObsBatch:
    for name in OBS_SHAPES:
        arr = getattr(obs, name)
        setattr(obs, name, np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32))
    return obs
