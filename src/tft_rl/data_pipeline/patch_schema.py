"""Patch-invariant normalized schema for a TFT set (champions / traits / items / augments / portals).

The JSON produced here is the single source of truth consumed by the simulator, the
feature extractor and the surrogate combat model, so that a new patch only requires
re-running the CommunityDragon scraper.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tft_rl.constants import (
    AUG_CATS,
    COMBAT_STATS,
    DMG_TYPES,
    ROLE_TYPES,
    STAR_MULTIPLIERS,
    TARGET_TYPES,
)

_COSTS = (1, 2, 3, 4, 5)


class _Schema(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ChampionStats(_Schema):
    hp: float
    armor: float
    magic_resist: float = Field(alias="magicResist")
    damage: float
    attack_speed: float = Field(alias="attackSpeed")
    attack_range: float = Field(alias="range")
    initial_mana: float = Field(0.0, alias="initialMana")
    mana: float = 0.0
    crit_chance: float = Field(0.25, alias="critChance")

    @property
    def ad(self) -> float:
        return self.damage


class AbilityProfile(_Schema):
    damage_type: str
    targeting: str
    roles: list[str]
    base_power_by_star: list[float] = Field(min_length=3, max_length=3)
    cc_duration: float = 0.0
    shield_or_heal_ratio: float = 0.0
    source: str = "rules"

    @field_validator("damage_type")
    @classmethod
    def _dmg(cls, v: str) -> str:
        if v not in DMG_TYPES:
            raise ValueError(f"unknown damage_type {v!r}")
        return v

    @field_validator("targeting")
    @classmethod
    def _tgt(cls, v: str) -> str:
        if v not in TARGET_TYPES:
            raise ValueError(f"unknown targeting {v!r}")
        return v

    @field_validator("roles")
    @classmethod
    def _roles(cls, v: list[str]) -> list[str]:
        for r in v:
            if r not in ROLE_TYPES:
                raise ValueError(f"unknown role {r!r}")
        return sorted(set(v))


class ChampionDef(_Schema):
    api_name: str
    name: str
    cost: int = Field(ge=1, le=5)
    traits: list[str]
    stats: ChampionStats
    ability: AbilityProfile
    icon: str = ""

    def stats_for_star(self, star: int) -> dict[str, float]:
        """Base stats scaled to ``star`` (hp x1.8 / x3.24, ad x1.5 / x2.25)."""
        hp_mult, ad_mult = STAR_MULTIPLIERS[star]
        s = self.stats
        return {
            "hp": s.hp * hp_mult,
            "armor": s.armor,
            "mr": s.magic_resist,
            "ad": s.damage * ad_mult,
            "as": s.attack_speed,
            "range": s.attack_range,
            "mana_start": s.initial_mana,
            "mana_max": s.mana,
            "crit": s.crit_chance,
        }

    def power_for_star(self, star: int) -> float:
        return self.ability.base_power_by_star[star - 1]


class TraitDef(_Schema):
    api_name: str
    name: str
    breakpoints: list[int]
    #: One 7-dim vector (``COMBAT_STATS`` order) per breakpoint.
    bonus: list[list[float]]

    @field_validator("bonus")
    @classmethod
    def _bonus(cls, v: list[list[float]], info: Any) -> list[list[float]]:
        bps = info.data.get("breakpoints", [])
        if len(v) != len(bps):
            raise ValueError("trait bonus must have one row per breakpoint")
        for row in v:
            if len(row) != len(COMBAT_STATS):
                raise ValueError(f"trait bonus rows must have {len(COMBAT_STATS)} values")
        return v


class ItemDef(_Schema):
    api_name: str
    name: str
    composition: list[str] = Field(default_factory=list)
    is_component: bool = False
    #: Flat bonus on the 7 ``COMBAT_STATS`` channels.
    stat_bonus: list[float] = Field(default_factory=lambda: [0.0] * len(COMBAT_STATS))
    linked_trait_id: Optional[int] = None
    power_mult: float = Field(1.0, description="Estimated damage multiplier for damage-oriented items")

    @field_validator("stat_bonus")
    @classmethod
    def _len7(cls, v: list[float]) -> list[float]:
        if len(v) != len(COMBAT_STATS):
            raise ValueError(f"stat_bonus must have {len(COMBAT_STATS)} values")
        return v


class AugmentDef(_Schema):
    api_name: str
    name: str
    tier: int = Field(ge=1, le=3)
    categories: list[str]
    combat_stat_deltas: list[float] = Field(default_factory=lambda: [0.0] * len(COMBAT_STATS))
    econ_gold_est: float = 0.0
    linked_trait_id: Optional[int] = None
    #: Trait granted as +1/+2 toward its breakpoint (emblems / crests / crowns).
    trait_bonus: int = 0

    @field_validator("categories")
    @classmethod
    def _cats(cls, v: list[str]) -> list[str]:
        for c in v:
            if c not in AUG_CATS:
                raise ValueError(f"unknown augment category {c!r}")
        return sorted(set(v))

    @field_validator("combat_stat_deltas")
    @classmethod
    def _len7(cls, v: list[float]) -> list[float]:
        if len(v) != len(COMBAT_STATS):
            raise ValueError(f"combat_stat_deltas must have {len(COMBAT_STATS)} values")
        return v


class PortalDef(_Schema):
    name: str
    #: [gold_mult, item_mult, xp_mult, hp_delta/50, aug_t1, aug_t2, aug_t3, 4 special flags]
    vector: list[float] = Field(min_length=11, max_length=11)
    augment_tier_weights: list[float] = Field(min_length=3, max_length=3)


class PatchData(_Schema):
    set_number: int
    set_name: str = ""
    patch: str = ""
    source: str = "cdragon"
    champions: list[ChampionDef]
    traits: list[TraitDef]
    items: list[ItemDef]
    augments: list[AugmentDef]
    portals: list[PortalDef]

    # -- lookups ---------------------------------------------------------------------
    def champion_index(self) -> dict[str, int]:
        return {c.api_name: i for i, c in enumerate(self.champions)}

    def champion_name_index(self) -> dict[str, int]:
        return {_norm_key(c.name): i for i, c in enumerate(self.champions)}

    def item_index(self) -> dict[str, int]:
        return {it.api_name: i for i, it in enumerate(self.items)}

    def augment_index(self) -> dict[str, int]:
        return {a.api_name: i for i, a in enumerate(self.augments)}

    def trait_index(self) -> dict[str, int]:
        return {t.api_name: i for i, t in enumerate(self.traits)}

    def component_ids(self) -> list[int]:
        return [i for i, it in enumerate(self.items) if it.is_component]

    def completed_ids(self) -> list[int]:
        return [i for i, it in enumerate(self.items) if not it.is_component]

    def champions_of_cost(self, cost: int) -> list[int]:
        return [i for i, c in enumerate(self.champions) if c.cost == cost]

    # -- serialization ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=1, by_alias=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PatchData":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def to_json(self) -> str:
        return self.model_dump_json(indent=1, by_alias=True)


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def zero_stats() -> list[float]:
    return [0.0] * len(COMBAT_STATS)


def stat_index(name: str) -> int:
    return COMBAT_STATS.index(name)
