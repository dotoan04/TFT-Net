"""Micro-TFT: an 8-player simulator whose rules and content are loaded from the patch JSON.

One environment step = one action of the learning agent (seat 0) followed by one action of
every opponent.  A planning phase ends when all players pass or after
``max_actions_per_prep`` agent actions; then every board fights through the surrogate
ensemble (the agent receives the uncertainty-penalized ``safe_win_prob``, opponents the
plain mean probability).
"""

from __future__ import annotations

import random
from typing import Any, Callable, Optional

import numpy as np
import torch

from tft_rl.config import EnvConfig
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
    AUGMENT_ROUNDS,
    BASE_PLAYER_DAMAGE,
    BENCH_SIZE,
    COMBAT_STATS,
    ITEM_DROP_ROUNDS,
    MAX_LEVEL,
    MAX_STREAK_BONUS,
    NUM_HEXES,
    PLACEMENT_REWARDS,
    POOL_COPIES_BY_COST,
    ROLL_COST,
    ROUND_LABELS,
    SHOP_ODDS,
    TOTAL_ROUNDS,
    XP_COST,
    XP_PER_BUY,
)
from tft_rl.data_pipeline.dataset import AnchorGenerator, Board, encode_boards
from tft_rl.data_pipeline.feature_extractor import (
    FeatureExtractor,
    ObsBatch,
    empty_obs,
    flatten_obs,
)
from tft_rl.data_pipeline.patch_schema import PatchData
from tft_rl.models.surrogate import SurrogateEnsemble
from tft_rl.sim.bots import BotPolicy
from tft_rl.sim.entities import PlayerState, UnitInstance
from tft_rl.sim.masking import (
    DST_BENCH,
    DST_OWNED_OFFSET,
    ITEM_OFFSET,
    SHOP_OFFSET,
    ActionMasks,
    MaskView,
    ShopView,
    UnitView,
    compute_masks,
    is_action_valid,
)

MAX_OWNED = 20
LeaguePolicy = Callable[[np.ndarray, dict[str, np.ndarray]], tuple[int, int, int]]


def streak_bonus(streak: int) -> int:
    for threshold, gold in MAX_STREAK_BONUS:
        if abs(streak) >= threshold:
            return gold
    return 0


def sell_value(cost: int, star: int) -> int:
    return max(1, cost * 3 ** (star - 1) - (star - 1))


class MicroTFTEnv:
    """Single-lobby environment (8 seats).  Not thread-safe; run one per process."""

    def __init__(
        self,
        cfg: EnvConfig,
        patch: PatchData,
        ensemble: Optional[SurrogateEnsemble] = None,
        seed: Optional[int] = None,
        league_policy: Optional[LeaguePolicy] = None,
    ) -> None:
        self.cfg = cfg
        self.patch = patch
        self.ensemble = ensemble
        self.league_policy = league_policy
        self.fx = FeatureExtractor(patch)
        self.max_units = 12
        self.agent_id = 0
        self.n_players = cfg.n_players
        self.rng = random.Random(cfg.seed if seed is None else seed)
        self._champ_cost = np.asarray([c.cost for c in patch.champions], dtype=np.int64)
        self._pool_init = np.asarray([POOL_COPIES_BY_COST[c.cost] for c in patch.champions], dtype=np.int64)
        self._aug_by_tier = {
            t: [i for i, a in enumerate(patch.augments) if a.tier == t] or list(range(len(patch.augments)))
            for t in (1, 2, 3)
        }
        self._components = patch.component_ids()
        self._uid = 0
        self.players: list[PlayerState] = []
        self.bots: dict[int, BotPolicy] = {}
        self.league_seats: set[int] = set()
        self.pool = self._pool_init.copy()
        self.portal_idx = 0
        self.round_idx = -1
        self.stage = 1
        self.round_in_stage = 1
        self.prep_steps = 0
        self.passed: list[bool] = []
        self.done = False
        self.pairing: dict[int, int] = {}
        self.bot_idle_prob = float(cfg.bot_idle_prob)  # curriculum: share of prep rounds a bot skips
        self._idle_bots: set[int] = set()
        self._opp_cache: dict[int, np.ndarray] = {}
        self.reset(seed)

    # --------------------------------------------------------------------------------------
    # Setup
    # --------------------------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng.seed(seed)
        self.portal_idx = self.rng.randrange(len(self.patch.portals))
        portal = self.patch.portals[self.portal_idx]
        self.pool = self._pool_init.copy()
        self.players = [
            PlayerState(i, hp=100.0 + portal.vector[3] * 50.0) for i in range(self.n_players)
        ]
        self.bots = {}
        self.league_seats = set()
        names = list(self.cfg.bots) or ["tempo"]
        for pid in range(1, self.n_players):
            if self.league_policy is not None and self.rng.random() < self.cfg.league_fraction:
                self.league_seats.add(pid)
            else:
                self.bots[pid] = BotPolicy(
                    names[(pid - 1) % len(names)], self.patch, self.fx, self.rng.randrange(1 << 30)
                )
        self.round_idx = -1
        self.stage, self.round_in_stage = 1, 0
        self.done = False
        self.passed = [False] * self.n_players
        self._strength_cache: dict[int, tuple[tuple, float]] = {}
        self._start_round()
        return self.obs_flat(self.agent_id), {"is_new_round": True, "stage": self.stage}

    # --------------------------------------------------------------------------------------
    # Views
    # --------------------------------------------------------------------------------------
    def mask_view(self, p: PlayerState) -> MaskView:
        units = [UnitView(u.champ_idx, u.star, len(u.items), True) for _, u in p.board_units()]
        units += [UnitView(u.champ_idx, u.star, len(u.items), False) for _, u in p.bench_units()]
        return MaskView(
            gold=p.gold,
            level=p.level,
            units=units[:MAX_OWNED],
            bench_free=p.bench_free,
            shop=[ShopView(s.champ_idx, s.cost) for s in p.shop],
            item_bench=list(p.item_bench),
            in_augment_phase=any(o >= 0 for o in p.aug_options),
            aug_options=list(p.aug_options),
            aug_reroll_used=list(p.aug_reroll_used),
            can_act=not self.passed[p.player_id],
            board_hexes=[u is not None for u in p.board],
        )

    def action_masks(self, pid: int = 0) -> ActionMasks:
        return compute_masks(self.mask_view(self.players[pid]))

    def _new_unit(self, champ_idx: int, star: int = 1) -> UnitInstance:
        self._uid += 1
        return UnitInstance(champ_idx, star, [], self._uid)

    # --------------------------------------------------------------------------------------
    # Round flow
    # --------------------------------------------------------------------------------------
    def _start_round(self) -> None:
        self.round_idx += 1
        if self.round_idx >= TOTAL_ROUNDS:
            self._finish_game()
            return
        self.stage, self.round_in_stage = ROUND_LABELS[self.round_idx]
        portal = self.patch.portals[self.portal_idx]
        gold_mult, item_mult, xp_mult = portal.vector[0], portal.vector[1], portal.vector[2]
        for p in self.players:
            if not p.alive:
                continue
            if self.stage == 1:  # minion rounds: flat income, no combat
                income = int(round((3 + self.round_idx) * gold_mult))
            else:
                income = int(round(5 * gold_mult)) + p.interest + streak_bonus(p.streak)
            p.gold += income
            if self.stage >= 2:
                p.add_xp(int(round(2 * xp_mult)))
            self.refresh_shop(p)
            if self.round_idx in ITEM_DROP_ROUNDS:
                for _ in range(int(item_mult) + int(self.rng.random() < item_mult % 1.0)):
                    self._give_component(p)
            if self.round_idx in AUGMENT_ROUNDS:
                self._offer_augments(p)
        self._assign_pairings()
        self.prep_steps = 0
        self.passed = [not p.alive for p in self.players]
        # decided once per round so an idle bot keeps whatever board it already has
        self._idle_bots = {pid for pid in self.bots if self.rng.random() < self.bot_idle_prob}
        self._opp_cache = {}

    def _assign_pairings(self) -> None:
        alive = [p.player_id for p in self.players if p.alive]
        order = alive[:]
        self.rng.shuffle(order)
        self.pairing = {}
        for i, pid in enumerate(order):
            self.pairing[pid] = order[(i + 1) % len(order)] if len(order) > 1 else pid

    def _offer_augments(self, p: PlayerState) -> None:
        weights = self.patch.portals[self.portal_idx].augment_tier_weights
        self._sample_options(p, self.rng.choices((1, 2, 3), weights=weights)[0])

    def _sample_options(self, p: PlayerState, tier: int) -> None:
        pool = [i for i in self._aug_by_tier[tier] if i not in p.aug_options]
        p.aug_options = self.rng.sample(pool, k=min(3, len(pool)))
        while len(p.aug_options) < 3:
            p.aug_options.append(-1)
        p.aug_reroll_used = [False, False, False]

    def _give_component(self, p: PlayerState) -> None:
        if not self._components:
            return
        for j, it in enumerate(p.item_bench):
            if it < 0:
                p.item_bench[j] = self.rng.choice(self._components)
                return

    # --------------------------------------------------------------------------------------
    # Shop / pool
    # --------------------------------------------------------------------------------------
    def refresh_shop(self, p: PlayerState) -> None:
        odds = SHOP_ODDS[max(1, min(p.level, MAX_LEVEL))]
        for slot in p.shop:
            if not slot.empty:
                self.pool[slot.champ_idx] += 1
                slot.champ_idx, slot.cost = -1, 0
        for slot in p.shop:
            cost = self.rng.choices((1, 2, 3, 4, 5), weights=odds)[0]
            avail = np.flatnonzero((self._champ_cost == cost) & (self.pool > 0))
            if avail.size == 0:
                avail = np.flatnonzero(self.pool > 0)
                if avail.size == 0:
                    break
            champ = int(self.rng.choices(avail.tolist(), weights=self.pool[avail].tolist())[0])
            self.pool[champ] -= 1
            slot.champ_idx, slot.cost = champ, int(self._champ_cost[champ])

    def _return_to_pool(self, u: UnitInstance) -> None:
        self.pool[u.champ_idx] += u.copies

    def _bench_add(self, p: PlayerState, u: UnitInstance) -> bool:
        pos = p.first_free_bench()
        if pos >= 0:
            p.bench[pos] = u
            return True
        return False

    def _unequip(self, p: PlayerState, u: UnitInstance) -> None:
        for it in u.items:
            for j, slot in enumerate(p.item_bench):
                if slot < 0:
                    p.item_bench[j] = it
                    break
        u.items = []

    def _auto_merge(self, p: PlayerState) -> int:
        """Combine 3 identical copies into the next star level; returns number of upgrades."""
        upgrades = 0
        while True:
            groups: dict[tuple[int, int], list[UnitInstance]] = {}
            for u in p.iter_units():
                groups.setdefault((u.champ_idx, u.star), []).append(u)
            target = next(
                (((c, st), us) for (c, st), us in groups.items() if len(us) >= 3 and st < 3), None
            )
            if target is None:
                return upgrades
            members = sorted(target[1], key=lambda u: (all(b is not u for b in p.board), u.uid))
            keep = members[0]
            for extra in members[1:3]:
                self._unequip(p, extra)          # released items go back to the item bench
                for pos, b in enumerate(p.board):
                    if b is extra:
                        p.board[pos] = None
                for pos, b in enumerate(p.bench):
                    if b is extra:
                        p.bench[pos] = None
            keep.star += 1
            upgrades += 1

    def _eliminate(self, p: PlayerState, placement: int) -> None:
        p.alive = False
        p.placement = placement
        for u in p.all_units():
            self._return_to_pool(u)
        for slot in p.shop:
            if not slot.empty:
                self.pool[slot.champ_idx] += 1
                slot.champ_idx, slot.cost = -1, 0
        p.board = [None] * NUM_HEXES
        p.bench = [None] * BENCH_SIZE

    # --------------------------------------------------------------------------------------
    # Action application
    # --------------------------------------------------------------------------------------
    def apply_action(self, p: PlayerState, action: tuple[int, int, int]) -> dict[str, Any]:
        a_type, src, dst = int(action[0]), int(action[1]), int(action[2])
        events: dict[str, Any] = {"star_ups": 0, "equipped": False, "bought_cost": 0, "interest_gain": 0}
        interest_before = p.interest
        if a_type == ACT_LEVEL:
            p.gold -= XP_COST
            p.add_xp(XP_PER_BUY)
        elif a_type == ACT_ROLL:
            p.gold -= ROLL_COST
            self.refresh_shop(p)
        elif a_type == ACT_BUY:
            self._buy(p, src - SHOP_OFFSET)
            events["bought_cost"] = 1
            events["star_ups"] = self._auto_merge(p)
            if len(p.bench) > BENCH_SIZE and p.bench[-1] is None:
                p.bench.pop()
        elif a_type == ACT_SELL:
            self._sell(p, src)
        elif a_type == ACT_MOVE:
            self._move(p, src, dst)
        elif a_type == ACT_EQUIP:
            self._equip(p, src - ITEM_OFFSET, dst - DST_OWNED_OFFSET)
            events["equipped"] = True
        elif a_type in ACT_PICK_AUG:
            self._pick_augment(p, ACT_PICK_AUG.index(a_type))
        elif a_type in ACT_REROLL_AUG:
            k = ACT_REROLL_AUG.index(a_type)
            tier = self.patch.augments[p.aug_options[k]].tier
            p.aug_options[k] = -2  # temporarily excluded from re-sampling
            self._sample_options_keep(p, tier, k)
            p.aug_reroll_used[k] = True
        events["interest_gain"] = p.interest - interest_before
        return events

    def pool_total(self) -> int:
        """Copies in the shared pool + owned + sitting in shops (invariant: constant)."""
        owned = sum(u.copies for p in self.players for u in p.all_units())
        shops = sum(1 for p in self.players for s in p.shop if not s.empty)
        return int(self.pool.sum()) + owned + shops

    def _buy(self, p: PlayerState, slot_idx: int) -> None:
        slot = p.shop[slot_idx]
        champ = slot.champ_idx
        p.gold -= slot.cost
        overflow = p.bench_free == 0
        if overflow:
            p.bench.append(None)  # temporary slot; freed again by the merge it triggers
        pos = p.first_free_bench()
        p.bench[pos] = self._new_unit(champ)
        slot.champ_idx, slot.cost = -1, 0
        if overflow:
            self._auto_merge(p)
            if p.bench[-1] is not None:  # defensive: should not happen (mask guarantees merge)
                extra = p.bench[-1]
                self._return_to_pool(extra)
                self._unequip(p, extra)
            while len(p.bench) > BENCH_SIZE and p.bench[-1] is None:
                p.bench.pop()

    def _sell(self, p: PlayerState, owned_idx: int) -> None:
        u = p.unit_by_index(owned_idx)
        if u is None:
            return
        p.gold += sell_value(self._champ_cost[u.champ_idx], u.star)
        self._unequip(p, u)
        for pos, b in enumerate(p.board):
            if b is u:
                p.board[pos] = None
        for pos, b in enumerate(p.bench):
            if b is u:
                p.bench[pos] = None
        self._return_to_pool(u)

    def _move(self, p: PlayerState, owned_idx: int, dst: int) -> None:
        on_board, pos = p.owned_location(owned_idx)
        u = p.board[pos] if on_board else p.bench[pos]
        if u is None:
            return
        if on_board:
            if dst == DST_BENCH:
                free = p.first_free_bench()
                if free >= 0:
                    p.board[pos], p.bench[free] = None, u
            elif dst != pos:
                p.board[pos], p.board[dst] = p.board[dst], p.board[pos]
        elif 0 <= dst < NUM_HEXES:
            p.bench[pos], p.board[dst] = p.board[dst], p.bench[pos]

    def _equip(self, p: PlayerState, item_slot: int, owned_idx: int) -> None:
        item = p.item_bench[item_slot]
        u = p.unit_by_index(owned_idx)
        if item < 0 or u is None or not u.has_item_space():
            return
        u.items.append(item)
        p.item_bench[item_slot] = -1

    def _sample_options_keep(self, p: PlayerState, tier: int, k: int) -> None:
        taken = {o for o in p.aug_options if o >= 0} | set(p.augments)
        pool = [i for i in self._aug_by_tier[tier] if i not in taken]
        p.aug_options[k] = self.rng.choice(pool) if pool else -1

    def _pick_augment(self, p: PlayerState, k: int) -> None:
        aug = p.aug_options[k]
        if aug < 0:
            return
        a = self.patch.augments[aug]
        p.augments.append(aug)
        p.aug_options = [-1, -1, -1]
        gold_mult = self.patch.portals[self.portal_idx].vector[0]
        if a.econ_gold_est > 0:
            p.gold += int(round(a.econ_gold_est * gold_mult))
        if "item" in a.categories:
            self._give_component(p)
        if a.linked_trait_id is not None and a.trait_bonus > 0:
            p.extra_traits[a.linked_trait_id] = p.extra_traits.get(a.linked_trait_id, 0) + a.trait_bonus

    # --------------------------------------------------------------------------------------
    # Step
    # --------------------------------------------------------------------------------------
    def step(self, action: tuple[int, int, int]) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        cfg = self.cfg
        agent = self.players[self.agent_id]
        potential_before = self._potential(agent)
        masks = self.action_masks(self.agent_id)
        if not is_action_valid(masks, int(action[0]), int(action[1]), int(action[2])):
            action = (ACT_PASS, 0, 0)  # defensive: never crash on an illegal proposal
        events = self.apply_action(agent, action)
        # dense shaping is potential-based: F = reward_scale * (phi(s') - phi(s))
        reward = cfg.reward_scale * (self._potential(agent) - potential_before)
        # Every agent decision counts towards the prep cap, so a policy that keeps proposing
        # illegal actions (e.g. PASS while an augment is pending) cannot stall the game.
        self.prep_steps += 1
        if not any(o >= 0 for o in agent.aug_options) and int(action[0]) == ACT_PASS:
            self.passed[self.agent_id] = True
        for pid in range(1, self.n_players):
            p = self.players[pid]
            if not p.alive or self.passed[pid]:
                continue
            self._opponent_turn(p)
        info: dict[str, Any] = {
            "is_new_round": False, "stage": self.stage, "round": self.round_idx,
            "star_ups": events["star_ups"], "league_seats": len(self.league_seats),
        }
        finished = all(self.passed[p.player_id] for p in self.players if p.alive) \
            or self.prep_steps >= cfg.max_actions_per_prep
        if finished:
            combat = self._resolve_combat()
            reward += combat["reward"]
            info.update(combat)
            self._start_round()
            info["is_new_round"] = True
            info["stage"] = self.stage
        info["placement"] = self.players[self.agent_id].placement
        return self.obs_flat(self.agent_id), float(reward), self.done, info

    def _opponent_turn(self, p: PlayerState) -> None:
        pid = p.player_id
        if pid in self.league_seats and self.league_policy is not None:
            if any(o >= 0 for o in p.aug_options):  # league seats pick like a tempo bot
                if pid not in self.bots:
                    self.bots[pid] = BotPolicy("tempo", self.patch, self.fx, self.rng.randrange(1 << 30))
            else:
                masks = self.action_masks(pid)
                obs = self.obs_flat(pid)
                action = self.league_policy(obs, {
                    "type_mask": masks.type_mask, "src_mask": masks.src_mask, "dst_mask": masks.dst_mask,
                })
                if not is_action_valid(masks, *action) or int(action[0]) == ACT_PASS:
                    self.passed[pid] = True
                else:
                    self.apply_action(p, action)
                return
        masks = self.action_masks(pid)
        if pid in self._idle_bots and not any(o >= 0 for o in p.aug_options):
            self.passed[pid] = True
            return
        action = self.bots[pid].act(p, masks, self.stage)
        if action[0] == ACT_PASS:
            self.passed[pid] = True
        else:
            self.apply_action(p, action)

    def _potential(self, p: PlayerState) -> float:
        """Dense-shaping potential, normalised to roughly ``[0, 1]`` per term.

        * ``w_field_units`` x copy-equivalents on the board / 9
        * ``w_star_up``    x extra value of merged board units / 9
        * ``w_item_equip`` x items carried by *board* units / (3 x 9)
        * ``w_level``      x (level - 1) / 9
        * ``w_pairs``      x pairs held (board or bench) / 9
        * ``w_strength``   x surrogate solo score of the board (0 empty, 1 = nine 2-star units)
        * ``w_interest``   x interest tier / 5

        A unit at star ``s`` is worth ``v(s) = (3**s - 1) / 2`` copy-equivalents (1, 4, 13):
        three copies merge into a unit worth the copies plus one, so a star-up *on the board*
        is rewarded instead of being punished as "two units fewer".  Nothing is divided by
        ``level``: the potential is increasing in units, stars, items and level, so no action
        that strengthens the board (levelling up in particular) can lower it.

        Using a potential (F = phi(s') - phi(s)) makes buy/sell/re-equip cycles sum to zero,
        so the dense terms cannot be farmed without fielding a real board.
        """
        cfg = self.cfg
        values = [(3.0 ** u.star - 1.0) / 2.0 for _, u in p.board_units()]
        items = sum(len(u.items) for _, u in p.board_units())
        strength = self._board_strength(p) if cfg.w_strength > 0.0 and self.ensemble is not None else 0.0
        return (
            cfg.w_field_units * sum(values) + cfg.w_star_up * sum(v - 1.0 for v in values) / 3.0
            + cfg.w_item_equip * items / 3.0 + cfg.w_level * (max(p.level, 1) - 1) + cfg.w_pairs * self._pairs(p)
        ) / 9.0 + cfg.w_strength * strength + cfg.w_interest * p.interest / 5.0

    @staticmethod
    def _pairs(p: PlayerState) -> int:
        """Champions held in two copies of the same star (board or bench): one more copy merges."""
        counts: dict[tuple[int, int], int] = {}
        for u in p.iter_units():
            key = (u.champ_idx, u.star)
            counts[key] = counts.get(key, 0) + 1
        return sum(1 for n in counts.values() if n >= 2)

    def _strength_norm(self) -> tuple[float, float]:
        """Solo score of an empty board and of nine 2-star units (first ensemble member)."""
        cached = getattr(self, "_strength_norm_cache", None)
        if cached is None:
            probe = [Board(units=[]), Board(units=[(i, 2, []) for i in range(min(9, len(self.patch.champions)))])]
            enc = {k: torch.from_numpy(v) for k, v in encode_boards(probe, self.patch, self.fx, self.max_units).items()}
            with torch.no_grad():
                s = self.ensemble.models[0].solo_score(enc)
            cached = (float(s[0]), float(s[1]))
            self._strength_norm_cache = cached
        return cached

    def _board_strength(self, p: PlayerState) -> float:
        """Standardised surrogate solo score of a board, cached until that board changes.

        Only the first ensemble member is evaluated and only when the units, augments or
        traits of the board change: this is a shaping hint, not a win probability.
        """
        key = (
            tuple((u.champ_idx, u.star, tuple(u.items)) for _, u in p.board_units()),
            tuple(p.augments), tuple(sorted(p.extra_traits.items())), self.portal_idx,
        )
        cached = self._strength_cache.get(p.player_id)
        if cached is not None and cached[0] == key:
            return cached[1]
        enc = {k: torch.from_numpy(v)
               for k, v in encode_boards([self._board(p)], self.patch, self.fx, self.max_units).items()}
        with torch.no_grad():
            score = float(self.ensemble.models[0].solo_score(enc)[0])
        empty, reference = self._strength_norm()
        strength = (score - empty) / max(reference - empty, 1e-6)
        self._strength_cache[p.player_id] = (key, strength)
        return strength

    # --------------------------------------------------------------------------------------
    # Combat
    # --------------------------------------------------------------------------------------
    def _board(self, p: PlayerState) -> Board:
        return Board(
            units=[(u.champ_idx, u.star, list(u.items)) for _, u in p.board_units()],
            augment_ids=(list(p.augments) + [-1, -1, -1])[:3],
            portal_id=self.portal_idx,
            extra_trait_counts=dict(p.extra_traits),
        )

    @torch.no_grad()
    def _resolve_combat(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "reward": 0.0, "combat_win": None, "hp_lost": 0.0, "uncertainty": 0.0,
        }
        alive = [p for p in self.players if p.alive]
        cfg = self.cfg
        if self.stage == 1 or len(alive) < 2:
            for p in alive:
                p.rounds_survived += 1
            return result
        arrays = encode_boards([self._board(p) for p in alive], self.patch, self.fx, self.max_units)
        order = list(range(len(alive)))
        self.rng.shuffle(order)
        pairs = [(order[i], order[i + 1], False) for i in range(0, len(order) - 1, 2)]
        if len(order) % 2 == 1:
            # odd player out fights a copy of another board: only the real player is affected
            pairs.append((order[-1], order[self.rng.randrange(len(order) - 1)], True))
        probs = self._match_probs(
            arrays, alive, [(a, b) for a, b, _ in pairs],
            [alive[a].player_id == self.agent_id for a, _, _ in pairs],
            [alive[b].player_id == self.agent_id for _, b, _ in pairs],
        )
        outcome: dict[int, tuple[bool, float]] = {}
        for (ia, ib, is_ghost), (p_a, _p_b, std, alive_a, alive_b) in zip(pairs, probs):
            a, b = alive[ia], alive[ib]
            a_wins = self.rng.random() < p_a
            survivors = max(1, int(round(alive_a if a_wins else alive_b)))
            winner, loser = (a, b) if a_wins else (b, a)
            damage = BASE_PLAYER_DAMAGE.get(self.stage, 14) + survivors
            winner.gold += 1
            outcome[winner.player_id] = (True, 0.0)
            if not is_ghost:
                loser.hp -= damage
                outcome[loser.player_id] = (False, float(damage))
            elif not a_wins:          # the ghost owner lost against the copied board
                a.hp -= damage
                outcome[a.player_id] = (False, float(damage))
            if a.player_id == self.agent_id:
                result.update(combat_win=a_wins, hp_lost=0.0 if a_wins else float(damage), uncertainty=std)
            elif b.player_id == self.agent_id and not is_ghost:
                result.update(combat_win=not a_wins, hp_lost=float(damage) if a_wins else 0.0,
                              uncertainty=std)
        for p in alive:
            win, _ = outcome.get(p.player_id, (False, 0.0))
            p.last_result_win = win
            p.streak = (p.streak + 1 if p.streak > 0 else 1) if win else (p.streak - 1 if p.streak < 0 else -1)
            p.rounds_survived += 1
        agent = self.players[self.agent_id]
        won = bool(result["combat_win"])
        result["reward"] = cfg.reward_scale * (
            cfg.w_combat_win * (1.0 if won else -0.5)
            - cfg.w_hp_loss * result["hp_lost"] - cfg.w_uncertainty * result["uncertainty"]
        )
        # eliminations: lowest HP first; the agent's placement follows the lobby order
        n_alive = len(alive)
        for p in sorted((p for p in alive if p.hp <= 0), key=lambda q: (q.hp, q.player_id)):
            self._eliminate(p, n_alive)
            n_alive -= 1
        if not agent.alive:
            self.done = True
            assert agent.placement is not None
            result["reward"] += cfg.reward_scale * PLACEMENT_REWARDS[agent.placement - 1]
            result["placement"] = agent.placement
        elif n_alive == 1:
            self.done = True
            agent.placement = 1
            result["reward"] += cfg.reward_scale * PLACEMENT_REWARDS[0]
            result["placement"] = 1
        return result

    def _match_probs(
        self, arrays: dict[str, np.ndarray], alive: list[PlayerState], pairs: list[tuple[int, int]],
        a_is_agent: list[bool], b_is_agent: list[bool],
    ) -> list[tuple[float, float, float, float, float]]:
        tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
        a_idx = torch.tensor([a for a, _ in pairs])
        b_idx = torch.tensor([b for _, b in pairs])
        board_a = {k: v[a_idx] for k, v in tensors.items()}
        board_b = {k: v[b_idx] for k, v in tensors.items()}
        if self.ensemble is not None:
            out = self.ensemble.evaluate_safe_matchup(board_a, board_b)
            mean = out["mean_prob"].numpy()
            safe = out["safe_win_prob"].numpy()
            safe_b = out["safe_win_prob_b"].numpy()
            std = out["std_prob"].numpy()
            alive_a = out["alive_a"].numpy()
            alive_b = out["alive_b"].numpy()
        else:  # analytic fallback (no surrogate available)
            sa = np.asarray([self._analytic_strength(alive[a]) for a, _ in pairs])
            sb = np.asarray([self._analytic_strength(alive[b]) for _, b in pairs])
            mean = 1.0 / (1.0 + np.exp(-(sa - sb) / (0.18 * np.maximum(sa, sb))))
            safe, safe_b, std = mean, 1.0 - mean, np.zeros_like(mean)
            alive_a = np.asarray([max(1, len(alive[a].board_units())) for a, _ in pairs], dtype=np.float32)
            alive_b = np.asarray([max(1, len(alive[b].board_units())) for _, b in pairs], dtype=np.float32)
        return [
            (
                float(safe[i] if a_is_agent[i] else mean[i]),
                float(safe_b[i] if b_is_agent[i] else 1.0 - mean[i]),
                float(std[i]), float(alive_a[i]), float(alive_b[i]),
            )
            for i in range(len(pairs))
        ]

    def _analytic_strength(self, p: PlayerState) -> float:
        gen = getattr(self, "_anchor_gen", None)
        if gen is None:
            gen = AnchorGenerator(self.patch, self.fx, self.max_units, 0)
            self._anchor_gen = gen
        return gen.board_strength(self._board(p))

    def _finish_game(self) -> None:
        alive = sorted((p for p in self.players if p.alive), key=lambda q: (-q.hp, q.player_id))
        for place, p in enumerate(alive, start=1):
            p.placement = place
        self.done = True

    # --------------------------------------------------------------------------------------
    # Observations
    # --------------------------------------------------------------------------------------
    def _unit_bonus(self, p: PlayerState, u: UnitInstance, team_bonus: np.ndarray) -> tuple[np.ndarray, float]:
        bonus = team_bonus.copy()
        power_mult = 1.0
        for it in u.items:
            bonus += np.asarray(self.patch.items[it].stat_bonus, dtype=np.float32)
            power_mult *= self.patch.items[it].power_mult
        for aug in p.augments:
            bonus += np.asarray(self.patch.augments[aug].combat_stat_deltas, dtype=np.float32)
        return bonus, power_mult

    def _fill_units(self, p: PlayerState, obs: ObsBatch) -> None:
        """Fill owned-unit tokens (board in hex order, then bench)."""
        board_units = [u for u in p.board if u is not None]
        bench_units = [u for u in p.bench if u is not None]
        champs = [u.champ_idx for u in board_units]
        ratio, active, team_bonus = self.fx.trait_summary(champs, p.extra_traits)
        units = (board_units + bench_units)[:MAX_OWNED]
        if not units:
            return
        n = len(units)
        aug_bonus = np.zeros(len(COMBAT_STATS), dtype=np.float32)
        for aug in p.augments:
            aug_bonus += np.asarray(self.patch.augments[aug].combat_stat_deltas, dtype=np.float32)
        bonus = np.repeat((team_bonus + aug_bonus)[None], n, axis=0)
        power_mult = np.ones(n, dtype=np.float32)
        q = np.full(n, -1, dtype=np.int64)
        r = np.full(n, -1, dtype=np.int64)
        pos_of = {id(u): k for k, u in enumerate(p.board) if u is not None}
        for i, u in enumerate(units):
            pos = pos_of.get(id(u))
            if pos is not None:
                q[i], r[i] = pos % 7, pos // 7
            for it in u.items:
                bonus[i] += np.asarray(self.patch.items[it].stat_bonus, dtype=np.float32)
                power_mult[i] *= self.patch.items[it].power_mult
        obs.unit_cont[:n] = self.fx.unit_rows(
            [u.champ_idx for u in units], [u.star for u in units], bonus, q, r,
            [ratio] * n, [active] * n, power_mult,
        )
        for i, u in enumerate(units):
            uid, item_ids = self.fx.unit_ids(u.champ_idx, u.items)
            obs.unit_ids[i] = uid
            obs.item_ids[i] = item_ids
            obs.owned_mask[i] = 1.0

    def build_obs(self, pid: int) -> ObsBatch:
        p = self.players[pid]
        obs = empty_obs()
        self._fill_units(p, obs)
        in_aug = any(o >= 0 for o in p.aug_options)
        board_champs = [u.champ_idx for _, u in p.board_units()]
        ratio, active, _ = self.fx.trait_summary(board_champs, p.extra_traits)
        # shop
        filled = [s for s, slot in enumerate(p.shop) if not slot.empty]
        if filled:
            obs.shop_cont[filled] = self.fx.shop_rows([p.shop[s].champ_idx for s in filled])
        for s in filled:
            slot = p.shop[s]
            obs.shop_ids[s] = slot.champ_idx + 1
            obs.shop_mask[s] = 1.0
            obs.shop_extra[s] = self.fx.shop_extra_vector(
                slot.cost, p.owned_copies(slot.champ_idx), self.fx.trait_match_ratio(slot.champ_idx, board_champs),
                p.gold >= slot.cost,
            )
        for j, it in enumerate(p.item_bench):
            if it >= 0:
                obs.item_bench[j] = it + 1
                obs.item_mask[j] = 1.0
        obs.portal[:] = self.fx.portal_vector(self.portal_idx)
        for s in range(3):
            aug = p.aug_options[s] if in_aug else (p.augments[s] if s < len(p.augments) else -1)
            if aug >= 0:
                linked = self.patch.augments[aug].linked_trait_id
                if linked is None:
                    match = 0.0
                else:
                    name = self.patch.traits[linked].api_name
                    match = float(any(name in self.patch.champions[c].traits for c in board_champs))
                obs.aug_vec[s] = self.fx.augment_row(aug, match)
                obs.aug_mask[s] = 1.0
        obs.global_vec[:] = self.fx.global_vector(
            self.stage, self.round_in_stage, p.hp, p.gold, p.level, p.xp, p.streak,
            p.board_count, in_aug, sum(1 for q in self.players if q.alive),
        )
        if not self._opp_cache:
            self._refresh_opp_cache()
        for k, (qid, vec) in enumerate(sorted(self._opp_cache.items())):
            if k >= 7:
                break
            obs.opp[k] = vec
        return obs

    def _refresh_opp_cache(self) -> None:
        me = self.players[self.agent_id]
        my_champs = {u.champ_idx for u in me.all_units()}
        self._opp_cache = {}
        for q in self.players:
            if q.player_id == self.agent_id:
                continue
            units = [u for _, u in q.board_units()]
            strength = sum(
                self.fx.unit_power(u.champ_idx, u.star, u.items, np.zeros(7, dtype=np.float32)) for u in units
            )
            contested = (
                sum(1 for u in units if u.champ_idx in my_champs) / len(units) if units else 0.0
            )
            self._opp_cache[q.player_id] = self.fx.opponent_vector(
                q.hp, q.gold, q.level, q.streak, strength, contested, q.alive,
                self.pairing.get(self.agent_id) == q.player_id, q.board_count,
                sum(len(u.items) for u in units), q.avg_star(), len(q.augments),
            )

    def obs_flat(self, pid: int) -> np.ndarray:
        return flatten_obs(self.build_obs(pid))
