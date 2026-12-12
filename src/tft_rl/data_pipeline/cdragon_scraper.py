"""CommunityDragon static data scraper.

Downloads ``cdragon/tft/en_us.json`` (cached on disk, refreshed only with ``--force`` or when
the ETag / Last-Modified header changes), detects the newest playable set and normalizes it
into the patch-invariant :class:`~tft_rl.data_pipeline.patch_schema.PatchData` schema.

Nothing in here is hard-coded per champion: ability profiles, item stat bonuses and
augment profiles are derived with deterministic rules from the raw text / variables.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx

from tft_rl.constants import (
    POOL_COPIES_BY_COST,
    ROLE_TYPES,
)
from tft_rl.data_pipeline.patch_schema import (
    AbilityProfile,
    AugmentDef,
    ChampionDef,
    ChampionStats,
    ItemDef,
    PatchData,
    PortalDef,
    TraitDef,
)

log = logging.getLogger(__name__)

CDRAGON_URL = "https://raw.communitydragon.org/latest/cdragon/tft/en_us.json"
DEFAULT_RAW_PATH = Path("data/raw/cdragon_latest.json")

MIN_CHAMPIONS = 20
MIN_VARIABLE_COVERAGE = 0.5
STAR_IDX = (1, 2, 3)  # ability.variables values are [tier0, 1star, 2star, 3star, ...]

_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"@([^@\s]+)@")
_ROMAN = {"I": 1, "II": 2, "III": 3}
_POWER_GROWTH = (1.0, 1.55, 2.6)

_CC_RE = re.compile(
    r"\bstun|\bknock(?:ed|ing)?\s?(?:up|back|aside)|\bdisarm|\bsuppress|\btaunt|\bfreeze|\bcharm"
    r"|\bsnare|\broot(?:ed)?\b|\bsleep|\bsilence|\bfear",
    re.I,
)
_SHIELD_HEAL_RE = re.compile(
    r"\bshields?\b|\bheals?\b|\bhealing\b|restore[sd]?\s[^.]*\bhealth|regenerat|omnivamp|lifesteal",
    re.I,
)
_BUFF_RE = re.compile(r"\ball(?:y|ies|ied)\b", re.I)
_AOE_BACK_RE = re.compile(
    r"farthest|furthest|back[- ]?row|backline|back[- ]?most|most distant|rearmost|highest health", re.I
)
_AOE_FRONT_RE = re.compile(
    r"nearby enemies|adjacent|\bcone\b|in a (?:line|cone)|all enemies|largest (?:group|clump)"
    r"|most enemies|enemies within|\bradius|bounce|enemies in\b|every enemy|closest\s+@?\w*@?\s*enemies"
    r"|splits? between|each enemy|\barea\b|enemies take",
    re.I,
)
_DAMAGE_VAR_RE = re.compile(r"^(?:AD|AP|Magic|Physical|True|Modified|Total|Primary|Secondary|Bonus)*(Damage|Dmg)", re.I)
_NOT_DAMAGE_RE = re.compile(r"Reduct|Reduction|Amp$|Taken|Share|Threshold|PerSecondCap", re.I)


# --------------------------------------------------------------------------------------
# Download / cache
# --------------------------------------------------------------------------------------
def download_raw(
    path: str | Path = DEFAULT_RAW_PATH,
    force: bool = False,
    url: str = CDRAGON_URL,
    client: httpx.Client | None = None,
    timeout: float = 120.0,
) -> Path | None:
    """Ensure a cached copy of the CommunityDragon JSON exists at ``path``.

    Returns the path, or ``None`` when the file is missing and the download failed.
    """
    path = Path(path)
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta: dict[str, str] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        if path.exists() and not force:
            try:
                head = client.head(url)
                remote = {k.lower(): head.headers[k] for k in ("etag", "last-modified") if k in head.headers}
                cached = {k: v for k, v in meta.items() if k in ("etag", "last-modified")}
                if head.status_code == 200 and remote and remote == cached:
                    log.info("CommunityDragon cache is up to date (%s)", remote)
                    return path
                log.info("Remote data changed (%s -> %s), re-downloading", cached, remote)
            except httpx.HTTPError as exc:  # offline: keep the cache
                log.warning("HEAD %s failed (%s); using cached file", url, exc)
                return path
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
                tmp.replace(path)
            new_meta = {k.lower(): resp.headers[k] for k in ("etag", "last-modified") if k in resp.headers}
            meta_path.write_text(json.dumps(new_meta), encoding="utf-8")
            log.info("Downloaded CommunityDragon data to %s", path)
            return path
        except (httpx.HTTPError, OSError) as exc:
            log.warning("Download failed (%s)", exc)
            return path if path.exists() else None
    finally:
        if owns_client:
            client.close()


# --------------------------------------------------------------------------------------
# Set detection
# --------------------------------------------------------------------------------------
def _standard_entry(data: dict[str, Any], number: int) -> dict[str, Any] | None:
    for entry in data.get("setData", []):
        if entry.get("number") == number and entry.get("mutator") == f"TFTSet{number}":
            return entry
    return None


def _valid_champions(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in entry.get("champions", []):
        cost = c.get("cost")
        if not isinstance(cost, int) or not 1 <= cost <= 5 or not c.get("traits"):
            continue
        stats = c.get("stats")
        if not isinstance(stats, dict) or any(stats.get(k) is None for k in ("hp", "armor", "magicResist", "damage")):
            continue
        out.append(c)
    return out


def set_is_playable(entry: dict[str, Any] | None) -> bool:
    """A set is usable when it has enough real champions whose abilities carry variables."""
    if not entry or not entry.get("traits"):
        return False
    champs = _valid_champions(entry)
    if len(champs) < MIN_CHAMPIONS:
        return False
    with_vars = sum(1 for c in champs if c.get("ability", {}).get("variables"))
    return with_vars / len(champs) >= MIN_VARIABLE_COVERAGE


def detect_set_number(data: dict[str, Any], override: int | None = None) -> int:
    """Largest integer set number with a playable standard entry (or the override)."""
    numbers = sorted(
        {int(e["number"]) for e in data.get("setData", []) if isinstance(e.get("number"), int)},
        reverse=True,
    )
    if override is not None:
        if not _standard_entry(data, override):
            raise ValueError(f"Set {override} has no standard entry in the CommunityDragon data")
        return override
    for n in numbers:
        entry = _standard_entry(data, n)
        if set_is_playable(entry):
            return n
        log.info("Skipping set %s: incomplete / unreleased data", n)
    raise ValueError("No playable set found in the CommunityDragon data")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _clean(desc: str) -> str:
    return _TAG_RE.sub(" ", desc or "")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _variable_map(ability: dict[str, Any]) -> dict[str, list[float]]:
    """name -> [1-star, 2-star, 3-star] numeric values (hashed / null entries dropped)."""
    out: dict[str, list[float]] = {}
    for var in ability.get("variables") or []:
        name = var.get("name")
        raw = var.get("value")
        if not isinstance(name, str) or name.startswith("{") or not isinstance(raw, list):
            continue
        vals: list[float] = []
        for idx in STAR_IDX:
            v = _num(raw[idx]) if idx < len(raw) else None
            if v is None:
                v = next((x for x in (_num(r) for r in raw) if x is not None), 0.0)
            vals.append(v)
        out[name] = vals
    return out


def _at_star(vals: list[float], star: int) -> float:
    return vals[min(max(star, 1), 3) - 1]


def _damage_variables(variables: dict[str, list[float]], desc: str) -> list[str]:
    referenced = {t.split(":")[-1] for t in _TOKEN_RE.findall(desc)}
    cands = [
        n for n in variables
        if _DAMAGE_VAR_RE.match(n) and not _NOT_DAMAGE_RE.search(n) and "Percent" not in n
    ]
    used = [n for n in cands if n in referenced or n.removeprefix("Modified") in referenced]
    return used or cands


def _ability_power_value(name: str, value: float, ad: float, hp: float, cost: int) -> float:
    """Convert a raw ability variable into a comparable damage number."""
    if value <= 0:
        return 0.0
    upper = name.upper()
    if "HP" in upper and value < 1.0:
        return value * hp
    if "AD" in upper and value < 15.0:  # AD ratio
        return value * ad
    if "AP" in upper and value <= 12.0:  # AP ratio, assumed 100 + 15 * cost ability power
        return value * (100.0 + 15.0 * cost)
    return value


def extract_ability_profile(champ: dict[str, Any]) -> AbilityProfile:
    """Rule based ability profile: damage type, targeting, roles, scaling, CC and sustain."""
    ability = champ.get("ability") or {}
    desc_raw = ability.get("desc") or ""
    desc = _clean(desc_raw)
    low = desc.lower()
    role = champ.get("role") or ""
    stats = champ.get("stats") or {}
    cost = int(champ.get("cost") or 1)
    rng = _num(stats.get("range")) or 1.0
    ad_by_star = [(_num(stats.get("damage")) or 50.0) * m for m in (1.0, 1.5, 2.25)]
    hp_by_star = [(_num(stats.get("hp")) or 550.0) * m for m in (1.0, 1.8, 3.24)]
    mana = _num(stats.get("mana")) or 100.0
    variables = _variable_map(ability)

    # --- damage type ---------------------------------------------------------------
    ad_score = 3 * desc_raw.count("%i:scaleAD%") + len(low.split("physical damage")) - 1
    ap_score = 3 * desc_raw.count("%i:scaleAP%") + len(low.split("magic damage")) - 1
    ad_score += 2 * sum(1 for n in variables if n.upper().startswith("AD"))
    ap_score += 2 * sum(1 for n in variables if n.upper().startswith("AP"))
    if role.startswith("AD"):
        ad_score += 3
    elif role.startswith("AP"):
        ap_score += 3
    elif role.startswith("H"):
        ad_score += 3
        ap_score += 3
    if "true damage" in low:
        damage_type = "true"
    elif ad_score > 0 and ap_score > 0 and min(ad_score, ap_score) >= 0.35 * max(ad_score, ap_score):
        damage_type = "mixed"
    elif ad_score > 0:
        damage_type = "physical"
    elif ap_score > 0:
        damage_type = "magic"
    else:
        damage_type = "physical" if rng <= 1.5 else "magic"

    # --- base power ----------------------------------------------------------------
    dmg_vars = _damage_variables(variables, desc_raw)
    power: list[float] = []
    for star in (1, 2, 3):
        best = 0.0
        for name in dmg_vars:
            v = _ability_power_value(name, _at_star(variables[name], star), ad_by_star[star - 1],
                                     hp_by_star[star - 1], cost)
            best = max(best, v)
        if best <= 0:  # safe fallback scaled by role and cost
            factor = {
                "ADCarry": 2.0, "APCaster": 2.0, "ADReaper": 1.8, "APReaper": 1.8,
                "ADFighter": 1.6, "APFighter": 1.6, "ADSpecialist": 1.3, "APSpecialist": 1.3,
                "ADTank": 1.0, "APTank": 1.0,
            }.get(role, 1.2 if rng <= 1.5 else 1.6)
            best = (60.0 + 30.0 * cost) * factor * _POWER_GROWTH[star - 1]
        power.append(round(min(best, 6000.0), 3))
    source = "variables" if dmg_vars else "role_fallback"

    # --- targeting -------------------------------------------------------------------
    has_damage = bool(dmg_vars) or "damage" in low
    sustains = bool(_SHIELD_HEAL_RE.search(low)) or any(
        n.lower().startswith(("shield", "heal")) for n in variables
    )
    n_targets = 1.0
    for n, vals in variables.items():
        if re.match(r"(NumEnemies|NumTargets|NumBounces|NumBolts|NumShots)", n):
            n_targets = max(n_targets, _at_star(vals, 1))
    if sustains and not has_damage:
        targeting = "self_ally"
    elif _AOE_BACK_RE.search(low):
        targeting = "aoe_back"
    elif _AOE_FRONT_RE.search(low) or n_targets >= 2:
        targeting = "aoe_front"
    else:
        targeting = "single"

    # --- roles -----------------------------------------------------------------------
    roles: set[str] = set()
    is_cc = bool(_CC_RE.search(low)) or any(
        "stun" in n.lower() and _at_star(v, 1) > 0 for n, v in variables.items()
    )
    is_tank = "Tank" in role or (rng <= 1.5 and sustains and not ("Carry" in role or "Caster" in role))
    if is_cc:
        roles.add("cc")
    if sustains:
        roles.add("shield_heal")
    if is_tank:
        roles.add("tank")
    if not is_tank and ("Carry" in role or "Fighter" in role or "Specialist" in role or rng > 1.5):
        roles.add("dps")
    if ("Caster" in role or "Reaper" in role or targeting == "single") and mana <= 60 and has_damage:
        roles.add("burst")
    if _BUFF_RE.search(low) and (targeting == "self_ally" or "grant" in low or "allies gain" in low):
        roles.add("buff")
    if not roles:
        roles.add("tank" if rng <= 1.5 else "dps")
    roles &= set(ROLE_TYPES)

    # --- cc / sustain magnitude ------------------------------------------------------
    cc_duration = 0.0
    for n, vals in variables.items():
        ln = n.lower()
        if ("stun" in ln or ("duration" in ln and is_cc and "damage" not in ln)) and _at_star(vals, 1) > 0:
            cc_duration = max(cc_duration, min(_at_star(vals, 1), 5.0))
    if is_cc and cc_duration == 0.0:
        cc_duration = 1.0
    if not is_cc:
        cc_duration = 0.0
    sustain = 0.0
    for n, vals in variables.items():
        ln = n.lower()
        if ln.startswith(("shield", "heal")) and "duration" not in ln:
            v = _at_star(vals, 1)
            if v <= 5.0:
                v *= hp_by_star[0]
            elif v <= 30.0:
                v *= 100.0
            sustain = max(sustain, v / max(hp_by_star[0], 1.0))
    return AbilityProfile(
        damage_type=damage_type,
        targeting=targeting,
        roles=sorted(roles),
        base_power_by_star=power,
        cc_duration=cc_duration,
        shield_or_heal_ratio=round(min(sustain, 3.0), 4),
        source=source,
    )


def _stat_vector(variables: dict[str, float]) -> list[float]:
    """Map free-form effect variables to the 7 combat-stat channels.

    Channel semantics: ``[hp, armor, mr, ad_frac, as_frac, crit_frac, mana]`` where
    ``ad_frac`` / ``as_frac`` are fractions of the holder's base stat (percent values
    such as ``10`` are converted to ``0.10``).
    """
    out = [0.0] * 7
    for key, raw in variables.items():
        v = _num(raw)
        if v is None or v == 0:
            continue
        k = key.lower()
        if "health" in k or k == "hp":
            out[0] += v * 1000.0 if abs(v) < 3.0 else v
        elif "damagereduction" in k or "durability" in k:
            out[1] += v * 200.0 if abs(v) < 1.0 else v
            out[2] += v * 200.0 if abs(v) < 1.0 else v
        elif "magicresist" in k or k in ("mr", "resists"):
            out[2] += v
        elif "armor" in k and not re.search(r"reduc|break|shred|pen|per", k):
            out[1] += v
        elif k in ("ad", "ap", "adap", "ad_ap", "bonusad", "bonusap", "abilitypower", "sp", "apad") or (
            ("attackdamage" in k or "abilitypower" in k) and "per" not in k and "percent" not in k
        ):
            out[3] += v if abs(v) < 3.0 else v / 100.0
        elif k in ("as", "attackspeed", "bonusas", "bonusattackspeed", "as_bonus") or (
            "attackspeed" in k and "per" not in k and "slow" not in k
        ):
            out[4] += v if abs(v) < 3.0 else v / 100.0
        elif ("crit" in k and "chance" in k) or k in ("crit", "critchance"):
            out[5] += v / 100.0 if abs(v) > 1.0 else v
        elif k in ("mana", "combatstartmana", "startmana", "manaonhit"):
            out[6] += v
        elif "shieldpercentamount" in k or (k.startswith("shield") and abs(v) < 1.0):
            out[0] += v * 1000.0
        elif ("percenthp" in k or "percentmaxhp" in k or "bonuspcercenthp" in k) and "attack" not in k:
            out[0] += v * 1000.0 if abs(v) < 3.0 else v
        elif k == "effectiveness":  # generic "item / trait effects are X% stronger"
            out[3] += v
    return [round(x, 4) for x in out]


def _frac(value: float) -> float:
    return value if abs(value) < 3.0 else value / 100.0


# --------------------------------------------------------------------------------------
# Section parsers
# --------------------------------------------------------------------------------------
def parse_traits(entry: dict[str, Any]) -> tuple[list[TraitDef], dict[str, str]]:
    """Parse traits; returns the list and a display-name -> apiName map."""
    by_name: dict[str, TraitDef] = {}
    for raw in entry.get("traits", []):
        bps: list[int] = []
        bonus: list[list[float]] = []
        for eff in raw.get("effects") or []:
            if not isinstance(eff.get("minUnits"), int):
                continue
            bps.append(int(eff["minUnits"]))
            bonus.append(_stat_vector(eff.get("variables") or {}))
        if not bps or not raw.get("name"):
            continue
        name = str(raw["name"])
        cand = TraitDef(api_name=raw["apiName"], name=name, breakpoints=bps, bonus=bonus)
        prev = by_name.get(name)
        if prev is None or len(cand.breakpoints) > len(prev.breakpoints):
            by_name[name] = cand
    traits = [by_name[n] for n in sorted(by_name)]
    return traits, {t.name: t.api_name for t in traits}


def parse_champions(entry: dict[str, Any], trait_map: dict[str, str]) -> list[ChampionDef]:
    out: dict[str, ChampionDef] = {}
    for raw in _valid_champions(entry):
        api = str(raw["apiName"])
        if not re.match(r"^TFT\d*_", api):  # skip summons / PvE monsters / event variants
            continue
        traits = [trait_map[t] for t in raw["traits"] if t in trait_map]
        if not traits:
            continue
        s = raw["stats"]
        try:
            stats = ChampionStats.model_validate({
                "hp": s.get("hp"),
                "armor": s.get("armor") or 0.0,
                "magicResist": s.get("magicResist") or 0.0,
                "damage": s.get("damage") or 0.0,
                "attackSpeed": s.get("attackSpeed") or 0.7,
                "range": s.get("range") or 1.0,
                "initialMana": s.get("initialMana") or 0.0,
                "mana": s.get("mana") or 100.0,
                "critChance": s.get("critChance") if s.get("critChance") is not None else 0.25,
            })
        except ValueError as exc:
            log.debug("Skipping champion %s: %s", api, exc)
            continue
        out[api] = ChampionDef(
            api_name=api,
            name=str(raw.get("name") or api),
            cost=int(raw["cost"]),
            traits=sorted(set(traits)),
            stats=stats,
            ability=extract_ability_profile(raw),
            icon=str(raw.get("squareIcon") or raw.get("icon") or ""),
        )
    champs = sorted(out.values(), key=lambda c: (c.cost, c.api_name))
    return champs


def _item_power_mult(effects: dict[str, Any]) -> float:
    mult = 1.0
    for key, raw in effects.items():
        v = _num(raw)
        if v is None or key.startswith("{"):
            continue
        k = key.lower()
        if k == "ap" and v > 3.0:  # ability power raises spell damage
            mult += 0.4 * v / 100.0
        if re.search(r"bonusdamage|damageamp|amp$|stackedamp|percentmaxhp|damageincrease", k) and abs(v) < 1.0:
            mult += 0.5 * v
        elif "shred" in k or "reduction" in k and "damage" not in k:
            mult += 0.1
    return round(min(mult, 1.6), 4)


def parse_items(data: dict[str, Any], set_number: int, trait_list: list[TraitDef]) -> list[ItemDef]:
    """Standard components + completed items of ``set_number`` (core + set emblems)."""
    trait_by_name = {t.name.lower(): i for i, t in enumerate(trait_list)}
    prefixes = ("TFT_Item_", f"TFT{set_number}_Item_")
    out: list[ItemDef] = []
    for raw in data.get("items", []):
        api = str(raw.get("apiName") or "")
        if raw.get("isAugment") or not api.startswith(prefixes):
            continue
        comp = [c for c in (raw.get("composition") or []) if isinstance(c, str)]
        tags = raw.get("tags") or []
        if "Consumable" in tags or not raw.get("name"):
            continue
        effects = raw.get("effects") or {}
        is_component = "component" in tags and not comp
        if not is_component and len(comp) != 2:
            continue
        name = str(raw["name"])
        linked = None
        if name.endswith("Emblem"):
            linked = trait_by_name.get(name[: -len("Emblem")].strip().lower())
        bonus = _stat_vector({k: v for k, v in effects.items() if isinstance(k, str)})
        # Completed pure-stat items are worth more than the sum of their parts: add the
        # "BonusDamage" style multipliers into ``power_mult``.
        out.append(ItemDef(
            api_name=api,
            name=name,
            composition=comp,
            is_component=is_component,
            stat_bonus=bonus,
            linked_trait_id=linked,
            power_mult=_item_power_mult(effects),
        ))
    # Keep only components that build into at least one kept item (drops obsolete ones).
    used = {c for it in out for c in it.composition}
    out = [it for it in out if not it.is_component or it.api_name in used]
    out.sort(key=lambda it: (not it.is_component, it.api_name))
    return out




def _augment_tier(api: str, name: str) -> int:
    m = re.search(r"\b(III|II|I)$", name.strip())
    if m:
        return _ROMAN[m.group(1)]
    for tier, word in ((3, "prismatic"), (2, "gold"), (1, "silver")):
        if word in name.lower() or word in api.lower():
            return tier
    m = re.search(r"_(I{1,3})$", api)
    if m:
        return _ROMAN[m.group(1)]
    # Crowns and "++" upgrades are prismatic, a single "heart" style bonus is silver.
    if re.search(r"\bcrown\b|\+\+", name, re.I):
        return 3
    if re.search(r"\bheart\b", name, re.I):
        return 1
    return 2


def parse_augments(
    entry: dict[str, Any], data: dict[str, Any], set_number: int, trait_list: list[TraitDef]
) -> list[AugmentDef]:
    trait_names = [(t.name.lower(), idx) for idx, t in enumerate(trait_list) if len(t.name) >= 3]
    raw_by_api = {i["apiName"]: i for i in data.get("items", []) if isinstance(i, dict)}
    out: dict[str, AugmentDef] = {}
    for api in entry.get("augments") or []:
        raw = raw_by_api.get(api)
        if raw is None or "Augment" not in api or not raw.get("name"):
            continue
        name = str(raw["name"])
        desc = _clean(raw.get("desc") or "")
        low = f"{name} {desc}".lower()
        effects = raw.get("effects") or {}
        cats: set[str] = set()
        if re.search(r"\bgold\b|interest|reroll|\bxp\b|experience", low):
            cats.add("econ")
        if re.search(r"component|\bitem\b|anvil|reforger|artifact|\bitems\b", low):
            cats.add("item")
        trait_bonus, linked = 0, None
        for tname, idx in trait_names:
            if re.search(rf"\b{re.escape(tname)}\b", low):
                linked = idx
                trait_bonus = 2 if re.search(r"\bcrown\b", low) else 1
        if linked is not None:
            cats.add("trait")
        if re.search(
            r"attack damage|attack speed|ability power|critical|damage amp|more damage|bonus damage"
            r"|\bdamage\b.*%|mana|execute", low,
        ):
            cats.add("combat_offense")
        if re.search(r"health|armor|magic resist|\bresists?\b|shield|\bheal|omnivamp|durability", low):
            cats.add("combat_defense")
        deltas = _stat_vector({k: v for k, v in effects.items() if isinstance(k, str)})
        if any(abs(x) > 0 for x in deltas[:6]):
            cats.add("combat_offense" if abs(deltas[3]) + abs(deltas[4]) + abs(deltas[5]) > 0 else "combat_defense")
        if not cats:
            cats.add("utility")
        gold = 0.0
        for key in ("Gold", "GoldAmount", "GoldToGive", "goldtogive", "BaseGold"):
            gold += min(_num(effects.get(key)) or 0.0, 60.0)
        for key, raw_v in effects.items():
            v = _num(raw_v)
            if v is None:
                continue
            k = key.lower()
            if "reroll" in k or "freeroll" in k:
                gold += 2.0 * min(v, 20.0)
            elif k in ("xp", "bonusxp"):
                gold += min(v, 40.0)
            elif "component" in k or "numcomponents" in k:
                gold += 6.0 * min(v, 6.0)
        if gold == 0.0:
            for sentence in desc.replace(";", ".").split("."):
                if "gold" in sentence.lower():
                    m = re.search(r"(\d+)\s*gold|gold[^\d]{0,20}(\d+)", sentence, re.I)
                    if m:
                        gold += float(m.group(1) or m.group(2))
        out[api] = AugmentDef(
            api_name=api,
            name=name,
            tier=_augment_tier(api, name),
            categories=sorted(cats),
            combat_stat_deltas=deltas,
            econ_gold_est=round(gold, 2),
            linked_trait_id=linked,
            trait_bonus=trait_bonus,
        )
    return [out[k] for k in sorted(out)]


#: name -> [gold_mult, item_mult, xp_mult, hp_delta/50, aug_t1, aug_t2, aug_t3, 4 special flags]
_PORTAL_TABLE: dict[str, tuple[list[float], list[float]]] = {
    "Standard": ([1.0, 1.0, 1.0, 0.0, 0.30, 0.55, 0.15, 0.0, 0.0, 0.0, 0.0], [0.30, 0.55, 0.15]),
    "Scuttle Puddle": ([1.25, 1.35, 1.0, 0.0, 0.30, 0.55, 0.15, 1.0, 0.0, 0.0, 0.0], [0.30, 0.55, 0.15]),
    "Prismatic Party": ([1.05, 1.0, 1.0, 0.0, 0.05, 0.15, 0.80, 0.0, 1.0, 0.0, 0.0], [0.05, 0.15, 0.80]),
    "Triple Gold": ([1.40, 1.0, 1.0, 0.0, 0.30, 0.55, 0.15, 0.0, 0.0, 1.0, 0.0], [0.30, 0.55, 0.15]),
    "Low-Econ": ([0.80, 0.85, 0.9, 0.0, 0.30, 0.55, 0.15, 0.0, 0.0, 0.0, 1.0], [0.30, 0.55, 0.15]),
}


def build_portals() -> list[PortalDef]:
    return [
        PortalDef(name=name, vector=vec, augment_tier_weights=weights)
        for name, (vec, weights) in _PORTAL_TABLE.items()
    ]


def parse_cdragon(data: dict[str, Any], set_number: int | None = None) -> PatchData:
    """Normalize a raw CommunityDragon document into :class:`PatchData`."""
    number = detect_set_number(data, set_number)
    entry = _standard_entry(data, number)
    assert entry is not None
    traits, trait_map = parse_traits(entry)
    champions = parse_champions(entry, trait_map)
    if not champions:
        raise ValueError(f"Set {number} has no valid champions")
    patch = PatchData(
        set_number=number,
        set_name=str(entry.get("name") or f"TFTSet{number}"),
        patch=str(data.get("version") or "latest"),
        source="cdragon",
        champions=champions,
        traits=traits,
        items=parse_items(data, number, traits),
        augments=parse_augments(entry, data, number, traits),
        portals=build_portals(),
    )
    log.info(
        "Parsed set %s: %d champions, %d traits, %d items, %d augments",
        number, len(champions), len(traits), len(patch.items), len(patch.augments),
    )
    return patch


def load_raw(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# Offline fallback
# --------------------------------------------------------------------------------------
_SYNTH_NAMES = [
    "Garen", "Ashe", "Lux", "Darius", "Vi", "Jinx", "Ahri", "Shen", "Sett", "Ezreal", "Yone",
    "Neeko", "Sejuani", "Aphelios", "Syndra", "Kayn", "Briar", "Karma", "Jhin", "Morgana",
    "Ornn", "Zed", "Sona", "Riven",
]
_SYNTH_TRAITS = [
    ("Brawler", [2, 4, 6], "hp"), ("Marksman", [2, 4], "as"), ("Arcanist", [2, 4, 6], "ap"),
    ("Vanguard", [2, 4], "armor"), ("Slayer", [2, 3, 4, 5], "ad"), ("Invoker", [2, 3, 4], "mana"),
    ("Mystic", [2, 3, 4], "mr"), ("Blaster", [2, 4], "ad"),
]
_SYNTH_COMPONENTS = [
    ("BFSword", {"AD": 0.10}), ("ChainVest", {"Armor": 20.0}), ("GiantsBelt", {"Health": 150.0}),
    ("NeedlesslyLargeRod", {"AP": 10.0}), ("NegatronCloak", {"MagicResist": 20.0}),
    ("RecurveBow", {"AS": 10.0}), ("SparringGloves", {"CritChance": 20.0}),
    ("TearOfTheGoddess", {"ManaRegen": 1.0}), ("Spatula", {}), ("FryingPan", {}),
]


def build_synthetic_patch_data(set_number: int = 99, seed: int = 7) -> PatchData:
    """Deterministic small patch used by CI / offline smoke tests (no network)."""
    import random

    rng = random.Random(seed)
    traits: list[TraitDef] = []
    for name, bps, stat in _SYNTH_TRAITS:
        bonus = []
        for k, _ in enumerate(bps):
            vec = [0.0] * 7
            scale = k + 1
            if stat == "hp":
                vec[0] = 150.0 * scale
            elif stat == "as":
                vec[4] = 0.10 * scale
            elif stat == "ap":
                vec[3] = 0.10 * scale
            elif stat == "armor":
                vec[1] = 20.0 * scale
                vec[2] = 10.0 * scale
            elif stat == "ad":
                vec[3] = 0.08 * scale
            elif stat == "mana":
                vec[6] = 5.0 * scale
            elif stat == "mr":
                vec[2] = 25.0 * scale
            bonus.append(vec)
        traits.append(TraitDef(api_name=f"S{set_number}_{name}", name=name, breakpoints=bps, bonus=bonus))

    champions: list[ChampionDef] = []
    pool_costs = [c for c in POOL_COPIES_BY_COST for _ in range(POOL_COPIES_BY_COST[c] // 2)]
    rng.shuffle(pool_costs)
    for i, name in enumerate(_SYNTH_NAMES):
        cost = i % 5 + 1
        melee = (i % 3 == 0) or (i % 5 == 1 and cost >= 3)
        t1 = traits[(i * 3) % len(traits)]
        t2 = traits[(i * 5 + 1) % len(traits)]
        hp = 500.0 + 70.0 * cost + (90.0 if melee else 0.0)
        ad = 45.0 + 5.0 * cost
        dmg = "physical" if melee else ("magic" if i % 2 else "mixed")
        roles = {"tank", "cc"} if melee and i % 2 == 0 else ({"tank"} if melee else {"dps", "burst"})
        if i % 4 == 0:
            roles.add("shield_heal")
        base_power = 70.0 + 45.0 * cost
        ability = AbilityProfile(
            damage_type=dmg,
            targeting=("aoe_front" if i % 4 == 2 else "single") if i % 3 else "aoe_back",
            roles=sorted(roles),
            base_power_by_star=[base_power * g for g in _POWER_GROWTH],
            cc_duration=1.0 if "cc" in roles else 0.0,
            shield_or_heal_ratio=0.25 if "shield_heal" in roles else 0.0,
            source="synthetic",
        )
        champions.append(ChampionDef(
            api_name=f"TFT{set_number}_{name}",
            name=name,
            cost=cost,
            traits=sorted({t1.api_name, t2.api_name}),
            stats=ChampionStats.model_validate({
                "hp": hp, "armor": 40.0 if melee else 25.0, "magicResist": 40.0 if melee else 25.0,
                "damage": ad, "attackSpeed": 0.65 + 0.02 * (i % 5), "range": 1.0 if melee else 4.0,
                "initialMana": 0.0, "mana": 50.0 + 5.0 * (i % 4), "critChance": 0.25,
            }),
            ability=ability,
        ))
    del pool_costs

    by_name = {t.api_name: t for t in traits}
    comps = [
        ItemDef(api_name=f"TFT_Item_{n}", name=n, is_component=True,
                stat_bonus=_stat_vector(eff), power_mult=1.0)
        for n, eff in _SYNTH_COMPONENTS
    ]
    comp = {c.api_name: c for c in comps}
    recipes = [
        ("Deathblade", ["BFSword", "BFSword"], {"AD": 0.55, "BonusDamage": 0.10}),
        ("InfinityEdge", ["BFSword", "SparringGloves"], {"AD": 0.35, "CritChance": 35.0}),
        ("WarmogsArmor", ["GiantsBelt", "GiantsBelt"], {"Health": 500.0, "BonusPercentHP": 0.18}),
        ("BrambleVest", ["ChainVest", "ChainVest"], {"Armor": 50.0}),
        ("DragonsClaw", ["NegatronCloak", "NegatronCloak"], {"MagicResist": 60.0}),
        ("RabadonsDeathcap", ["NeedlesslyLargeRod", "NeedlesslyLargeRod"], {"AP": 55.0, "BonusDamage": 0.15}),
        ("RapidFireCannon", ["RecurveBow", "RecurveBow"], {"AS": 45.0, "BonusDamage": 0.06}),
        ("BlueBuff", ["TearOfTheGoddess", "TearOfTheGoddess"], {"AD": 0.15, "AP": 15.0, "ManaRegen": 5.0}),
        ("GuardianAngel", ["BFSword", "ChainVest"], {"AD": 0.10, "Armor": 20.0, "AS": 15.0}),
        ("IonicSpark", ["NeedlesslyLargeRod", "NegatronCloak"], {"AP": 15.0, "MagicResist": 35.0, "Health": 150.0}),
        ("TitanicHydra", ["GiantsBelt", "RecurveBow"], {"Health": 150.0, "AS": 10.0}),
        ("JeweledGauntlet", ["NeedlesslyLargeRod", "SparringGloves"], {"AP": 35.0, "CritChance": 35.0}),
        ("BrawlerEmblem", ["Spatula", "GiantsBelt"], {"Health": 150.0}),
        ("MarksmanEmblem", ["FryingPan", "RecurveBow"], {"AS": 10.0}),
    ]
    items = comps + [
        ItemDef(
            api_name=f"TFT_Item_{n}", name=n, composition=[f"TFT_Item_{a}", f"TFT_Item_{b}"],
            stat_bonus=_stat_vector(eff), power_mult=_item_power_mult(eff),
            linked_trait_id=next(
                (i for i, t in enumerate(traits) if n.startswith(t.name)), None
            ),
        )
        for n, (a, b), eff in recipes
        if "Emblem" not in n or n[: -len("Emblem")] in {t.name for t in traits}
    ]
    del comp, by_name

    augments: list[AugmentDef] = []
    for tier, (suffix, mult) in enumerate((("I", 1.0), ("II", 1.6), ("III", 2.4)), start=1):
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_BladeDance{suffix}", name=f"Blade Dance {suffix}", tier=tier,
            categories=["combat_offense"],
            combat_stat_deltas=[0.0, 0.0, 0.0, 0.10 * mult, 0.10 * mult, 0.0, 0.0],
        ))
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_IronWall{suffix}", name=f"Iron Wall {suffix}", tier=tier,
            categories=["combat_defense"],
            combat_stat_deltas=[100.0 * mult, 10.0 * mult, 10.0 * mult, 0.0, 0.0, 0.0, 0.0],
        ))
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_RichGetRicher{suffix}", name=f"Rich Get Richer {suffix}", tier=tier,
            categories=["econ"], econ_gold_est=8.0 * mult,
        ))
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_BrawlerHeart{suffix}", name=f"Brawler Heart {suffix}", tier=tier,
            categories=["trait"], linked_trait_id=0, trait_bonus=tier - 1 if tier < 3 else 2,
        ))
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_ArtifactForge{suffix}", name=f"Artifact Forge {suffix}", tier=tier,
            categories=["item"], econ_gold_est=6.0 * mult,
        ))
        augments.append(AugmentDef(
            api_name=f"S{set_number}_Augment_Tactician{suffix}", name=f"Tactician {suffix}", tier=tier,
            categories=["utility"], econ_gold_est=2.0 * mult,
        ))

    return PatchData(
        set_number=set_number,
        set_name=f"SyntheticSet{set_number}",
        patch="synthetic",
        source="synthetic",
        champions=champions,
        traits=traits,
        items=items,
        augments=augments,
        portals=build_portals(),
    )


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def build_patch(
    set_number: int | None = None,
    force: bool = False,
    raw_path: str | Path = DEFAULT_RAW_PATH,
    out_dir: str | Path = "data/processed",
    offline_synthetic: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Fetch (if needed), parse and save the patch JSON; returns the written path."""
    out_dir = Path(out_dir)
    if offline_synthetic:
        patch = build_synthetic_patch_data()
    else:
        raw = download_raw(raw_path, force=force, client=client)
        if raw is None:
            raise RuntimeError(
                f"CommunityDragon data unavailable and no cache at {raw_path}; "
                "rerun with --offline-synthetic to build a synthetic patch"
            )
        patch = parse_cdragon(load_raw(raw), set_number)
    out = out_dir / f"patch_set{patch.set_number}.json"
    return patch.save(out)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build patch_set{N}.json from CommunityDragon")
    parser.add_argument("--set-number", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-download even if the cache is fresh")
    parser.add_argument("--raw", default=str(DEFAULT_RAW_PATH))
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--offline-synthetic", action="store_true")
    args = parser.parse_args(argv)
    out = build_patch(args.set_number, args.force, args.raw, args.out_dir, args.offline_synthetic)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
