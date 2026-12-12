"""CommunityDragon parser: schema, dimensions, ability profiles and offline fallback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tft_rl.constants import COMBAT_STATS, D_UNIT_CONT
from tft_rl.data_pipeline.cdragon_scraper import (
    build_synthetic_patch_data,
    detect_set_number,
    extract_ability_profile,
    parse_cdragon,
)
from tft_rl.data_pipeline.feature_extractor import FeatureExtractor, OBS_DIM
from tft_rl.data_pipeline.patch_schema import PatchData

SET = 77


def _champ(name: str, cost: int, traits: list[str], rng: int, role: str, desc: str, variables: list[dict]) -> dict:
    return {
        "apiName": f"TFT{SET}_{name}", "name": name, "cost": cost, "traits": traits, "role": role,
        "ability": {"desc": desc, "variables": variables},
        "stats": {"hp": 500.0 + 80 * cost, "armor": 30.0, "magicResist": 30.0, "damage": 50.0,
                  "attackSpeed": 0.7, "range": rng, "initialMana": 0.0, "mana": 60.0, "critChance": 0.25},
    }


@pytest.fixture(scope="module")
def raw() -> dict:
    champions = [
        _champ("Bruiser", 1, ["Brawler"], 1, "ADTank",
               "Slam the target dealing <physicalDamage>@ModifiedDamage@&nbsp;(%i:scaleAD%)</physicalDamage> "
               "physical damage and <TFTBonus>Stun</TFTBonus> them for @StunDuration@ seconds.",
               [{"name": "ADDamage", "value": [0, 150.0, 225.0, 340.0, 0, 0, 0]},
                {"name": "StunDuration", "value": [0, 1.5, 1.5, 2.0, 0, 0, 0]}]),
        _champ("Mage", 2, ["Arcanist"], 4, "APCaster",
               "Deal <magicDamage>@ModifiedDamage@&nbsp;(%i:scaleAP%)</magicDamage> magic damage to nearby enemies.",
               [{"name": "APDamage", "value": [0, 200.0, 300.0, 450.0, 0, 0, 0]}]),
        _champ("Cleric", 3, ["Brawler", "Arcanist"], 3, "APTank",
               "Heal the lowest Health ally for @Heal@ and grant them @AttackSpeed@ Attack Speed.",
               [{"name": "Heal", "value": [0, 120.0, 180.0, 270.0, 0, 0, 0]},
                {"name": "AttackSpeed", "value": [0, 0.3, 0.3, 0.5, 0, 0, 0]}]),
        _champ("Hybrid", 4, ["Blaster"], 3, "HFighter",
               "Deal <physicalDamage>@ADDamage@ (%i:scaleAD%)</physicalDamage> physical damage and "
               "<magicDamage>@APDamage@ (%i:scaleAP%)</magicDamage> magic damage split between the 3 closest enemies.",
               [{"name": "ADDamage", "value": [0, 180.0, 270.0, 400.0, 0, 0, 0]},
                {"name": "APDamage", "value": [0, 160.0, 240.0, 360.0, 0, 0, 0]}]),
        _champ("NoVars", 5, ["Blaster", "Arcanist"], 1, None, "Does something mysterious.", []),
        _champ("Monster", 1, [], 1, None, "PvE creep.", []),            # no traits -> filtered
        {"apiName": "TFT_BlueGolem", "name": "Golem", "cost": 1, "traits": ["Brawler"], "role": None,
         "ability": {"desc": "", "variables": []}, "stats": {"hp": 600.0}},
    ]
    # filler roster so the set passes the "playable set" threshold
    for i in range(16):
        champions.append(_champ(
            f"Filler{i:02d}", i % 5 + 1, [["Brawler"], ["Arcanist"], ["Blaster"]][i % 3], 1 + (i % 2) * 3,
            ["ADFighter", "APCaster"][i % 2],
            "Strike dealing <physicalDamage>@Damage@ (%i:scaleAD%)</physicalDamage> physical damage.",
            [{"name": "ADDamage", "value": [0, 100.0 + 20 * i, 150.0 + 30 * i, 225.0 + 45 * i, 0, 0, 0]}],
        ))
    traits = [
        {"apiName": f"TFT{SET}_Brawler", "name": "Brawler",
         "effects": [{"minUnits": 2, "variables": {"Health": 150.0}},
                     {"minUnits": 4, "variables": {"Health": 400.0, "HealthPercent": 0.1}}]},
        {"apiName": f"TFT{SET}_Arcanist", "name": "Arcanist",
         "effects": [{"minUnits": 2, "variables": {"AP": 20.0}}, {"minUnits": 4, "variables": {"AP": 50.0}},
                     {"minUnits": None, "variables": {}}]},
        {"apiName": f"TFT{SET}_Blaster", "name": "Blaster",
         "effects": [{"minUnits": 2, "variables": {"AD": 0.10, "AS": 10.0}}]},
        {"apiName": f"TFT{SET}_Dead", "name": "Dead", "effects": [{"minUnits": None, "variables": {}}]},
    ]
    items = [
        {"apiName": "TFT_Item_BFSword", "name": "B.F. Sword", "composition": [], "tags": ["component"],
         "effects": {"AD": 0.10}},
        {"apiName": "TFT_Item_ChainVest", "name": "Chain Vest", "composition": [], "tags": ["component"],
         "effects": {"Armor": 20.0}},
        {"apiName": "TFT_Item_GiantsBelt", "name": "Giant's Belt", "composition": [], "tags": ["component"],
         "effects": {"Health": 150.0}},
        {"apiName": "TFT_Item_Spatula", "name": "Spatula", "composition": [], "tags": ["component"], "effects": {}},
        {"apiName": "TFT_Item_Deathblade", "name": "Deathblade",
         "composition": ["TFT_Item_BFSword", "TFT_Item_BFSword"], "effects": {"AD": 0.55, "BonusDamage": 0.10}},
        {"apiName": "TFT_Item_WarmogsArmor", "name": "Warmog's Armor",
         "composition": ["TFT_Item_GiantsBelt", "TFT_Item_GiantsBelt"],
         "effects": {"Health": 500.0, "BonusPercentHP": 0.18}},
        {"apiName": f"TFT{SET}_Item_BrawlerEmblemItem", "name": "Brawler Emblem",
         "composition": ["TFT_Item_Spatula", "TFT_Item_GiantsBelt"], "effects": {"Health": 150.0}},
        {"apiName": "TFT_Item_RealmWrap", "name": "Consumable", "composition": [], "tags": ["Consumable"],
         "effects": {}},
        {"apiName": f"TFT{SET}_Augment_GoldRush", "name": "Gold Rush", "composition": [], "isAugment": True,
         "effects": {"Gold": 12.0}, "desc": "Gain 12 gold now."},
        {"apiName": f"TFT{SET}_Augment_BladesII", "name": "Blades II", "composition": [], "isAugment": True,
         "effects": {"AD": 15.0, "AS": 20.0}, "desc": "Your team gains 15% Attack Damage and 20% Attack Speed."},
        {"apiName": f"TFT{SET}_Augment_IronWallIII", "name": "Iron Wall III", "composition": [], "isAugment": True,
         "effects": {"Health": 250.0, "Armor": 30.0}, "desc": "Your team gains 250 Health and 30 Armor."},
        {"apiName": f"TFT{SET}_Augment_BrawlerCrown", "name": "Brawler Crown", "composition": [],
         "isAugment": True, "effects": {}, "desc": "Gain a Brawler Emblem and an item component anvil."},
        {"apiName": f"TFT{SET}_Augment_Mystery", "name": "Mystery Box", "composition": [], "isAugment": True,
         "effects": {}, "desc": "Something strange happens."},
    ]
    entry = {"name": f"TFTSet{SET}", "number": SET, "mutator": f"TFTSet{SET}", "champions": champions,
             "traits": traits, "augments": [i["apiName"] for i in items if "Augment" in i["apiName"]],
             "items": [i["apiName"] for i in items]}
    old = {"name": "TFTSet3", "number": 3, "mutator": "TFTSet3", "champions": champions[:2], "traits": traits,
           "augments": [], "items": []}
    return {"items": items, "setData": [old, entry], "sets": {str(SET): {"champions": champions}}}


@pytest.fixture(scope="module")
def patch(raw: dict) -> PatchData:
    return parse_cdragon(raw)


def test_detects_newest_playable_set(raw: dict) -> None:
    assert detect_set_number(raw) == SET
    assert detect_set_number(raw, override=3) == 3
    with pytest.raises(ValueError):
        detect_set_number(raw, override=99)


def test_champions_are_filtered_and_normalized(patch: PatchData) -> None:
    names = {c.name for c in patch.champions}
    assert {"Bruiser", "Mage", "Cleric", "Hybrid", "NoVars"} <= names
    assert len(names) == 21
    assert "Golem" not in names          # PvE monster with incomplete stats is dropped
    assert [c.cost for c in patch.champions] == sorted(c.cost for c in patch.champions)
    assert all(1 <= c.cost <= 5 and c.traits for c in patch.champions)
    assert all(t in patch.trait_index() for c in patch.champions for t in c.traits)
    assert all(len(bp) >= 1 for bp in (t.breakpoints for t in patch.traits))
    assert "Dead" not in {t.name for t in patch.traits}


def test_star_scaling(patch: PatchData) -> None:
    champ = next(c for c in patch.champions if c.name == "Mage")
    s1, s2, s3 = (champ.stats_for_star(k) for k in (1, 2, 3))
    assert s2["hp"] == pytest.approx(s1["hp"] * 1.8)
    assert s3["hp"] == pytest.approx(s1["hp"] * 3.24)
    assert s2["ad"] == pytest.approx(s1["ad"] * 1.5)
    assert s3["ad"] == pytest.approx(s1["ad"] * 2.25)
    assert s1["armor"] == s3["armor"]


def test_ability_profiles(patch: PatchData) -> None:
    by_name = {c.name: c.ability for c in patch.champions}
    assert by_name["Bruiser"].damage_type == "physical"
    assert "cc" in by_name["Bruiser"].roles and by_name["Bruiser"].cc_duration == pytest.approx(1.5)
    assert by_name["Mage"].damage_type == "magic"
    assert by_name["Mage"].targeting == "aoe_front"
    assert by_name["Cleric"].targeting == "self_ally"
    assert {"shield_heal", "buff"} <= set(by_name["Cleric"].roles)
    assert by_name["Cleric"].shield_or_heal_ratio > 0
    assert by_name["Hybrid"].damage_type == "mixed"
    assert by_name["Hybrid"].targeting == "aoe_front"
    # missing variables -> role / cost based fallback that still scales with star
    fb = by_name["NoVars"]
    assert fb.source == "role_fallback"
    assert fb.base_power_by_star[0] < fb.base_power_by_star[1] < fb.base_power_by_star[2]
    for ab in by_name.values():
        assert all(p >= 0 and np.isfinite(p) for p in ab.base_power_by_star)


def test_traits_items_augments(patch: PatchData) -> None:
    traits = {t.name: t for t in patch.traits}
    assert traits["Brawler"].breakpoints == [2, 4]
    assert traits["Brawler"].bonus[0][COMBAT_STATS.index("hp")] == pytest.approx(150.0)
    assert traits["Arcanist"].bonus[1][COMBAT_STATS.index("ad")] == pytest.approx(0.5)
    assert traits["Blaster"].bonus[0][COMBAT_STATS.index("as")] == pytest.approx(0.10)

    items = {i.api_name: i for i in patch.items}
    assert items["TFT_Item_BFSword"].is_component
    assert not items["TFT_Item_Deathblade"].is_component
    assert items["TFT_Item_Deathblade"].stat_bonus[COMBAT_STATS.index("ad")] == pytest.approx(0.55)
    assert items["TFT_Item_Deathblade"].power_mult > 1.0
    assert "TFT_Item_RealmWrap" not in items                       # consumables are dropped
    assert items[f"TFT{SET}_Item_BrawlerEmblemItem"].linked_trait_id == patch.trait_index()[f"TFT{SET}_Brawler"]

    augs = {a.api_name: a for a in patch.augments}
    assert augs[f"TFT{SET}_Augment_GoldRush"].tier == 2 and "econ" in augs[f"TFT{SET}_Augment_GoldRush"].categories
    assert augs[f"TFT{SET}_Augment_GoldRush"].econ_gold_est == pytest.approx(12.0)
    blades = augs[f"TFT{SET}_Augment_BladesII"]
    assert blades.tier == 2 and "combat_offense" in blades.categories
    assert blades.combat_stat_deltas[COMBAT_STATS.index("as")] == pytest.approx(0.20)
    assert augs[f"TFT{SET}_Augment_IronWallIII"].tier == 3
    crown = augs[f"TFT{SET}_Augment_BrawlerCrown"]
    assert crown.linked_trait_id == patch.trait_index()[f"TFT{SET}_Brawler"] and "trait" in crown.categories


def test_feature_rows_are_32_dim_and_finite(patch: PatchData) -> None:
    fx = FeatureExtractor(patch)
    for c_idx, champ in enumerate(patch.champions):
        for star in (1, 2, 3):
            row = fx.unit_row(c_idx, star, [0, 1, 2], np.full(len(COMBAT_STATS), 10.0, dtype=np.float32), q=3, r=2,
                              max_trait_ratio=0.5, active_trait_cnt=2, power_mult=1.2)
            assert row.shape == (D_UNIT_CONT,) and row.dtype == np.float32
            assert np.isfinite(row).all()
            assert row[9:13].sum() == pytest.approx(1.0) and row[13:17].sum() == pytest.approx(1.0)
    assert len(patch.portals) >= 5 and all(len(p.vector) == 11 for p in patch.portals)
    assert OBS_DIM > 1000


def test_patch_roundtrip(tmp_path: Path, patch: PatchData) -> None:
    out = patch.save(tmp_path / "patch_set77.json")
    loaded = PatchData.load(out)
    assert loaded == patch
    assert json.loads(out.read_text())["set_number"] == SET


def test_synthetic_fallback_is_valid() -> None:
    patch = build_synthetic_patch_data()
    assert patch.source == "synthetic" and len(patch.champions) >= 20
    assert len(patch.component_ids()) >= 8 and len(patch.augments) >= 9
    fx = FeatureExtractor(patch)
    for c_idx in range(len(patch.champions)):
        assert np.isfinite(fx.unit_row(c_idx, 1, [], np.zeros(7, dtype=np.float32))).all()
    assert {c.cost for c in patch.champions} == {1, 2, 3, 4, 5}


def test_extract_ability_profile_handles_missing_fields() -> None:
    champ = {"cost": 2, "stats": {"damage": 50, "hp": 600, "range": 1, "mana": 50}, "ability": {}}
    profile = extract_ability_profile(champ)
    assert profile.source == "role_fallback" and profile.roles and profile.damage_type in {
        "physical", "magic", "true", "mixed"}
