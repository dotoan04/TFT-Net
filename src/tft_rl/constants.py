"""Static game constants shared by the simulator, the feature extractor and the models.

Nothing in here is patch-specific: every champion / item / trait / augment number is
loaded at runtime from ``data/processed/patch_set{N}.json`` (see :mod:`patch_schema`).
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------
# Action space (hierarchical / autoregressive pointer heads)
# --------------------------------------------------------------------------------------
ACT_PASS = 0
ACT_LEVEL = 1
ACT_ROLL = 2
ACT_BUY = 3
ACT_SELL = 4
ACT_MOVE = 5
ACT_EQUIP = 6
ACT_PICK_AUG_0 = 7
ACT_PICK_AUG_1 = 8
ACT_PICK_AUG_2 = 9
ACT_REROLL_AUG_0 = 10
ACT_REROLL_AUG_1 = 11
ACT_REROLL_AUG_2 = 12
NUM_ACT_TYPES = 13

ACT_PICK_AUG: tuple[int, ...] = (ACT_PICK_AUG_0, ACT_PICK_AUG_1, ACT_PICK_AUG_2)
ACT_REROLL_AUG: tuple[int, ...] = (ACT_REROLL_AUG_0, ACT_REROLL_AUG_1, ACT_REROLL_AUG_2)

ACTION_NAMES: tuple[str, ...] = (
    "PASS", "LEVEL", "ROLL", "BUY", "SELL", "MOVE", "EQUIP",
    "PICK_AUG_0", "PICK_AUG_1", "PICK_AUG_2",
    "REROLL_AUG_0", "REROLL_AUG_1", "REROLL_AUG_2",
)

# Entity type embeddings of the 46 token input sequence.
ENT_GLOBAL = 0
ENT_OWNED = 1
ENT_SHOP = 2
ENT_ITEM_BENCH = 3
ENT_OPPONENT = 4
ENT_AUGMENT = 5
NUM_ENTITY_TYPES = 6

DMG_TYPES: tuple[str, ...] = ("physical", "magic", "true", "mixed")
TARGET_TYPES: tuple[str, ...] = ("single", "aoe_front", "aoe_back", "self_ally")
ROLE_TYPES: tuple[str, ...] = ("burst", "dps", "tank", "shield_heal", "cc", "buff")

AUG_CATS: tuple[str, ...] = (
    "combat_offense", "combat_defense", "econ", "item", "trait", "utility",
)

# --------------------------------------------------------------------------------------
# Tensor schema
# --------------------------------------------------------------------------------------
D_UNIT_CONT = 32
D_PORTAL = 11
D_AUG = 16
D_GLOBAL = 12
D_OPP = 12
D_SHOP_EXTRA = 4
N_ITEM_SLOTS = 3
N_AUG_SLOTS = 3

# The 7 "combat stat" channels used for item bonuses, trait bonuses and augment deltas.
COMBAT_STATS: tuple[str, ...] = ("hp", "armor", "mr", "ad", "as", "crit", "mana")

# --------------------------------------------------------------------------------------
# Core TFT economy / board rules
# --------------------------------------------------------------------------------------
SHOP_ODDS: dict[int, tuple[float, ...]] = {
    1: (1.00, 0.00, 0.00, 0.00, 0.00),
    2: (1.00, 0.00, 0.00, 0.00, 0.00),
    3: (0.75, 0.25, 0.00, 0.00, 0.00),
    4: (0.55, 0.30, 0.15, 0.00, 0.00),
    5: (0.45, 0.33, 0.20, 0.02, 0.00),
    6: (0.30, 0.40, 0.25, 0.05, 0.00),
    7: (0.19, 0.30, 0.40, 0.10, 0.01),
    8: (0.18, 0.27, 0.32, 0.20, 0.03),
    9: (0.10, 0.20, 0.25, 0.35, 0.10),
    10: (0.05, 0.10, 0.20, 0.40, 0.25),
}

XP_TO_NEXT: dict[int, int] = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 48, 8: 72, 9: 84, 10: 999}
POOL_COPIES_BY_COST: dict[int, int] = {1: 22, 2: 20, 3: 17, 4: 10, 5: 9}
MAX_LEVEL = 10
MAX_STREAK_BONUS: tuple[tuple[int, int], ...] = ((5, 3), (4, 2), (2, 1))

ROLL_COST = 2
XP_COST = 4
XP_PER_BUY = 4
MAX_INTEREST = 5
BENCH_SIZE = 9
BOARD_ROWS = 4
BOARD_COLS = 7
NUM_HEXES = BOARD_ROWS * BOARD_COLS  # 28; index 28 == "bench" destination for MOVE
DST_BENCH = NUM_HEXES
MAX_STAR = 3
STAR_MULTIPLIERS: dict[int, tuple[float, float]] = {1: (1.0, 1.0), 2: (1.8, 1.5), 3: (3.24, 2.25)}

# Round schedule: (stage, rounds_in_stage)
STAGE_ROUNDS: tuple[tuple[int, int], ...] = ((1, 4), (2, 6), (3, 6), (4, 6), (5, 5), (6, 5), (7, 5))
ROUND_LABELS: list[tuple[int, int]] = [
    (stage, r) for stage, n in STAGE_ROUNDS for r in range(1, n + 1)
]
TOTAL_ROUNDS = len(ROUND_LABELS)
AUGMENT_ROUND_LABELS: tuple[tuple[int, int], ...] = ((2, 1), (3, 2), (4, 2))
AUGMENT_ROUNDS: frozenset[int] = frozenset(ROUND_LABELS.index(lbl) for lbl in AUGMENT_ROUND_LABELS)
# Rounds at the end of which a random item component drops (stage-1 minions + stage bosses).
ITEM_DROP_ROUNDS: frozenset[int] = frozenset(
    list(range(0, 4)) + [ROUND_LABELS.index((s, n)) for s, n in STAGE_ROUNDS[1:] if s <= 6]
)

# Player damage taken by the loser: base per stage + surviving enemy units.
BASE_PLAYER_DAMAGE: dict[int, int] = {1: 0, 2: 2, 3: 5, 4: 7, 5: 9, 6: 11, 7: 14}

# Sparse end-of-game reward indexed by placement - 1.
PLACEMENT_REWARDS: tuple[float, ...] = (12.0, 8.0, 5.0, 2.5, -2.0, -5.0, -8.0, -12.0)
