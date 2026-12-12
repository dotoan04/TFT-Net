"""Fuzz test: 1000+ random *masked* actions never break the simulator's invariants."""

from __future__ import annotations

import numpy as np
import pytest

from tft_rl.constants import (
    ACT_BUY,
    ACT_EQUIP,
    ACT_MOVE,
    ACT_PASS,
    ACT_PICK_AUG,
    ACT_REROLL_AUG,
    N_ITEM_SLOTS,
)
from tft_rl.config import EnvConfig
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.sim.masking import (
    ActionMasks,
    DST_BENCH,
    DST_OWNED_OFFSET,
    ITEM_OFFSET,
    SHOP_OFFSET,
    MaskView,
    ShopView,
    UnitView,
    compute_masks,
    is_action_valid,
)
from tft_rl.sim.micro_tft_env import MicroTFTEnv

STEPS_PER_GAME = 200


@pytest.fixture(scope="module")
def patch():
    return build_synthetic_patch_data()


def random_valid_action(masks, rng: np.random.Generator) -> tuple[int, int, int]:
    assert masks.type_mask.any(), "the action mask must never be empty"
    a_type = int(rng.choice(np.flatnonzero(masks.type_mask)))
    srcs = np.flatnonzero(masks.src_mask[a_type])
    src = int(rng.choice(srcs)) if srcs.size else 0
    dsts = np.flatnonzero(masks.dst_mask[src])
    dst = int(rng.choice(dsts)) if dsts.size else 0
    return a_type, src, dst


def check_invariants(env: MicroTFTEnv) -> None:
    init = int(env._pool_init.sum())
    assert env.pool_total() == init, "shared pool must conserve every champion copy"
    assert int(env.pool.min()) >= 0
    for p in env.players:
        assert p.gold >= 0, "gold must never go negative"
        assert 1 <= p.level <= 10
        for u in p.all_units():
            assert len(u.items) <= N_ITEM_SLOTS, "a unit can hold at most 3 items"
            assert 1 <= u.star <= 3
        assert p.board_count <= p.level, "more units on the board than the level allows"
        assert len(p.bench) <= 9
        assert all(0 <= it < len(env.patch.items) for it in p.item_bench if it >= 0)


@pytest.mark.parametrize("seed", range(5))
def test_fuzz_random_legal_actions(patch, seed: int) -> None:
    env = MicroTFTEnv(EnvConfig(seed=seed, max_actions_per_prep=6), patch, None, seed=seed)
    rng = np.random.default_rng(seed)
    check_invariants(env)
    games = 0
    for _ in range(STEPS_PER_GAME):
        masks = env.action_masks(0)
        in_augment = any(o >= 0 for o in env.players[0].aug_options)
        assert masks.type_mask[ACT_PASS] or in_augment
        if in_augment:
            assert set(np.flatnonzero(masks.type_mask)) <= set(ACT_PICK_AUG) | set(ACT_REROLL_AUG)
        action = random_valid_action(masks, rng)
        assert is_action_valid(masks, *action)
        obs, reward, done, info = env.step(action)
        assert obs.shape == obs.shape and np.isfinite(obs).all()
        assert np.isfinite(reward)
        check_invariants(env)
        if done:
            assert 1 <= info["placement"] <= 8
            games += 1
            env.reset(seed=seed * 1000 + games)
            check_invariants(env)
    assert env.pool_total() == int(env._pool_init.sum())


def test_illegal_actions_are_coerced_to_pass(patch) -> None:
    env = MicroTFTEnv(EnvConfig(seed=1), patch, None, seed=1)
    masks = env.action_masks(0)
    illegal = next(a for a in range(13) if not masks.type_mask[a])
    obs, reward, done, _ = env.step((illegal, 0, 0))
    assert np.isfinite(obs).all() and env.players[0].gold >= 0
    env.step((-5, 99, 99))  # garbage indices must not crash either


def test_mask_semantics(patch) -> None:
    # 3 units on a level-3 board, 2 on the bench; every unit already holds 3 items
    units = [UnitView(i, 1, 3, True) for i in range(3)] + [UnitView(1, 1, 3, False), UnitView(2, 1, 3, False)]
    occupied = [h in (0, 3, 9) for h in range(28)]
    view = MaskView(gold=4, level=3, units=units, bench_free=7,
                    shop=[ShopView(3, 2), ShopView(4, 5), ShopView(-1, 0), ShopView(5, 1), ShopView(6, 3)],
                    item_bench=[0, -1, 1] + [-1] * 7, board_hexes=occupied)
    m = compute_masks(view)
    assert m.type_mask[ACT_BUY] and m.src_mask[ACT_BUY, SHOP_OFFSET + 3]
    assert not m.src_mask[ACT_BUY, SHOP_OFFSET + 1]          # cannot afford the 5-cost
    assert not m.src_mask[ACT_BUY, SHOP_OFFSET + 2]          # empty slot
    assert not m.type_mask[ACT_EQUIP]                        # no unit has a free item slot
    # full board (3 units, level 3): a bench unit may only swap with an occupied hex
    assert m.src_mask[ACT_MOVE, 4] and list(np.flatnonzero(m.dst_mask[4, :28])) == [0, 3, 9]
    assert m.dst_mask[0, DST_BENCH] and not m.dst_mask[4, DST_BENCH]
    assert m.dst_mask[0, :28].all()                          # any hex: move or swap

    # free item slots -> equip from every occupied item-bench slot to every eligible unit
    units = [UnitView(i, 1, 0, True) for i in range(3)] + [UnitView(2, 1, 3, False)]
    view = MaskView(gold=0, level=3, units=units, bench_free=8, shop=[ShopView(-1, 0)] * 5,
                    item_bench=[0, -1, 1] + [-1] * 7)
    m = compute_masks(view)
    assert m.type_mask[ACT_EQUIP]
    assert list(np.flatnonzero(m.src_mask[ACT_EQUIP])) == [ITEM_OFFSET, ITEM_OFFSET + 2]
    assert list(np.flatnonzero(m.dst_mask[ITEM_OFFSET])) == [DST_OWNED_OFFSET + i for i in range(3)]

    full_board = MaskView(gold=0, level=2, units=[UnitView(i, 1, 0, True) for i in range(2)]
                          + [UnitView(7, 1, 0, False)], bench_free=8,
                          shop=[ShopView(-1, 0)] * 5, item_bench=[-1] * 10)
    m = compute_masks(full_board)
    assert not m.src_mask[ACT_MOVE, 2]          # full board, hexes unknown: bench unit stays off

    below_cap = MaskView(gold=0, level=3, units=[UnitView(i, 1, 0, True) for i in range(2)]
                         + [UnitView(7, 1, 0, False)], bench_free=8,
                         shop=[ShopView(-1, 0)] * 5, item_bench=[-1] * 10)
    m = compute_masks(below_cap)
    assert m.dst_mask[2, :28].all() and not m.dst_mask[2, DST_BENCH]   # room left: any hex

    over = MaskView(gold=0, level=2, units=[UnitView(i, 1, 0, True) for i in range(3)]
                    + [UnitView(7, 1, 0, False)], bench_free=8, shop=[ShopView(-1, 0)] * 5,
                    item_bench=[-1] * 10)
    m = compute_masks(over)
    assert not m.src_mask[ACT_MOVE, 3]                        # bench unit cannot enter an over-cap board
    assert m.dst_mask[0, DST_BENCH] and not m.dst_mask[0, :28].any()
    assert not m.type_mask[ACT_BUY]                           # no gold / empty shop

    aug = MaskView(gold=50, level=8, units=units, bench_free=7, shop=[ShopView(3, 2)] * 5,
                   item_bench=[0] + [-1] * 9, in_augment_phase=True, aug_options=[5, -1, 9],
                   aug_reroll_used=[True, False, False])
    m = compute_masks(aug)
    assert list(np.flatnonzero(m.type_mask)) == [ACT_PICK_AUG[0], ACT_PICK_AUG[2], ACT_REROLL_AUG[2]]


def test_buy_with_full_bench_triggers_merge(patch) -> None:
    env = MicroTFTEnv(EnvConfig(seed=2), patch, None, seed=2)
    p = env.players[0]
    champ = 0
    p.bench = [env._new_unit(1 + i) for i in range(7)] + [env._new_unit(champ), env._new_unit(champ)]
    for u in p.bench:
        env.pool[u.champ_idx] -= 1
    p.shop[0].champ_idx, p.shop[0].cost = champ, 1
    p.gold = 10
    masks = env.action_masks(0)
    assert masks.src_mask[ACT_BUY, SHOP_OFFSET]
    env.apply_action(p, (ACT_BUY, SHOP_OFFSET, 0))
    check_invariants(env)
    assert len(p.bench) == 9 and sum(1 for u in p.bench if u is not None) == 8
    assert any(u.champ_idx == champ and u.star == 2 for u in p.bench)


def test_pool_accounts_for_eliminated_players(patch) -> None:
    env = MicroTFTEnv(EnvConfig(seed=3), patch, None, seed=3)
    victim = env.players[4]
    victim.hp = 0.0
    victim.board[0] = env._new_unit(0)
    env.pool[0] -= 1
    env.stage = 2
    env.round_idx = 4
    env._resolve_combat()
    assert not victim.alive and victim.placement == 8
    assert victim.shop[0].empty and not victim.all_units()
    check_invariants(env)


def test_vectorized_pools_agree(patch, tmp_path) -> None:
    from tft_rl.config import Config
    from tft_rl.sim.vec_env import SubprocEnvPool, SyncEnvPool, build_env_fns

    patch_path = str(patch.save(tmp_path / "patch_set99.json"))
    cfg = Config(env=EnvConfig(n_envs=2, seed=7, max_actions_per_prep=3))
    fns = build_env_fns(cfg, patch_path, None, 7)
    rng = np.random.default_rng(0)
    for pool in (SyncEnvPool(fns), SubprocEnvPool(fns)):
        obs, masks, infos = pool.reset()
        assert obs.shape[0] == 2 and infos[0]["is_new_round"]
        for _ in range(12):
            actions = np.asarray([
                random_valid_action(ActionMasks(masks["type_mask"][i], masks["src_mask"][i], masks["dst_mask"][i]), rng)
                for i in range(2)
            ])
            obs, rewards, dones, masks, infos = pool.step(actions)
            assert np.isfinite(obs).all() and np.isfinite(rewards).all()
        pool.close()


def test_board_never_exceeds_level(patch) -> None:
    """Regression: a bench unit used to enter an empty hex at a full board (level + 1 units)."""
    env = MicroTFTEnv(EnvConfig(seed=5), patch, None, seed=5)
    rng = np.random.default_rng(5)
    for _ in range(3000):
        if env.done:
            env.reset(seed=int(rng.integers(1 << 30)))
        m = env.action_masks(0)
        types = np.flatnonzero(m.type_mask)
        t = int(rng.choice(types))
        srcs = np.flatnonzero(m.src_mask[t])
        s = int(rng.choice(srcs)) if len(srcs) else 0
        dsts = np.flatnonzero(m.dst_mask[s])
        d = int(rng.choice(dsts)) if len(dsts) else 0
        env.step((t, s, d))
        p = env.players[0]
        assert p.board_count <= p.level, (p.board_count, p.level)
