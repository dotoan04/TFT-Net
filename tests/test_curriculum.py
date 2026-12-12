"""Reverse curriculum, potential shaping and the exploration bonus."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tft_rl.cli.train_ppo import build_trainer
from tft_rl.config import EnvConfig, load_config
from tft_rl.constants import ACT_PASS
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.models.tft_net import TFTNetV2
from tft_rl.sim.micro_tft_env import MicroTFTEnv


def _pass_through(env: MicroTFTEnv, rounds: int) -> None:
    target = env.round_idx + rounds
    while env.round_idx < target and not env.done:
        env.step((ACT_PASS, 0, 0))


def _clear(p) -> None:  # noqa: ANN001
    p.board = [None] * len(p.board)
    p.bench = [None] * len(p.bench)
    p.gold = 0


@pytest.fixture(scope="module")
def patch():
    return build_synthetic_patch_data()


# -- idle bots -----------------------------------------------------------------------------------
def test_idle_bots_skip_prep_rounds(patch) -> None:
    """With ``bot_idle_prob = 1`` the heuristic bots never act, with 0 they shop as usual."""
    idle = MicroTFTEnv(EnvConfig(seed=5), patch, None, seed=5)
    idle.bot_idle_prob = 1.0
    idle.reset(seed=5)
    _pass_through(idle, 6)
    assert idle.stage >= 2
    assert idle.bots and all(len(idle.players[pid].all_units()) == 0 for pid in idle.bots)
    assert all(idle.players[pid].gold > 0 for pid in idle.bots)     # income kept, nothing spent

    active = MicroTFTEnv(EnvConfig(seed=5), patch, None, seed=5)
    _pass_through(active, 6)
    assert sum(len(active.players[pid].all_units()) for pid in active.bots) > 0


def test_idle_share_is_sampled_per_round(patch) -> None:
    env = MicroTFTEnv(EnvConfig(seed=3), patch, None, seed=3)
    env.bot_idle_prob = 0.5
    env.reset(seed=3)
    seen: list[int] = []
    for _ in range(12):
        _pass_through(env, 1)
        seen.append(len(env._idle_bots))
        if env.done:
            break
    assert 0 < np.mean(seen) < len(env.bots)


# -- potential -----------------------------------------------------------------------------------
def test_potential_increases_with_units_merges_and_levels(patch) -> None:
    """Every action that strengthens the board raises phi; interest stays a minor term."""
    env = MicroTFTEnv(EnvConfig(seed=1), patch, None, seed=1)
    p = env.players[0]
    _clear(p)
    p.level = 4
    empty = env._potential(p)
    for h in range(3):
        p.board[h] = env._new_unit(0, 1)
    three_copies = env._potential(p)
    p.board[0] = env._new_unit(0, 2)
    p.board[1] = p.board[2] = None
    merged = env._potential(p)
    p.level = 5
    leveled = env._potential(p)
    w = EnvConfig()
    assert empty == pytest.approx(w.w_level * 3 / 9)          # the level term only
    assert three_copies == pytest.approx((w.w_field_units * 3 + w.w_level * 3) / 9)
    assert merged == pytest.approx((w.w_field_units * 4 + w.w_star_up + w.w_level * 3) / 9)
    assert leveled == pytest.approx(merged + w.w_level / 9)
    assert empty < three_copies < merged < leveled
    p.gold = 50
    assert env._potential(p) - leveled == pytest.approx(w.w_interest)
    p.gold = 0
    p.board[0] = None                             # losing the unit undoes its board terms exactly
    assert env._potential(p) == pytest.approx(leveled - w.w_field_units * 4 / 9 - w.w_star_up / 9)


class _StubSurrogate:
    """Solo score = number of units on the board (the shaping path only uses ``models[0]``)."""

    class _Net:
        @staticmethod
        def solo_score(enc):  # noqa: ANN001
            return enc["mask"].sum(1).float()

    models = [_Net()]


def test_potential_counts_pairs_and_surrogate_strength(patch) -> None:
    """Holding a pair and a stronger board both raise phi; bench units only count for pairs."""
    env = MicroTFTEnv(EnvConfig(seed=1, w_pairs=0.45, w_strength=0.3), patch, _StubSurrogate(), seed=1)
    p = env.players[0]
    _clear(p)
    p.level = 4
    base = env._potential(p)
    p.board[0] = env._new_unit(0, 1)
    one = env._potential(p)
    p.bench[0] = env._new_unit(0, 1)
    pair = env._potential(p)
    p.bench[1] = env._new_unit(1, 1)
    odd = env._potential(p)
    w = EnvConfig()
    assert one - base == pytest.approx((w.w_field_units + 0.3) / 9)      # field term + 1/9 of the reference board
    assert pair - one == pytest.approx(0.45 / 9)                           # two copies of one champion
    assert odd == pair                                                     # a different champion: no pair
    calls = len(env._strength_cache)
    assert env._potential(p) == odd and len(env._strength_cache) == calls  # cached while the board is unchanged
    p.augments = list(p.augments) + [0] if len(p.augments) < 3 else p.augments
    env._strength_cache.clear()
    no_surrogate = MicroTFTEnv(EnvConfig(seed=1, w_strength=0.3), patch, None, seed=1)
    assert no_surrogate._potential(no_surrogate.players[0]) == MicroTFTEnv(
        EnvConfig(seed=1), patch, None, seed=1)._potential(no_surrogate.players[0])


# -- exploration bonus ---------------------------------------------------------------------------
def test_normalized_entropy_is_option_agnostic() -> None:
    mask = torch.tensor([[True, True, False, True], [True, False, False, False]])
    logits = torch.tensor([[2.0, -1.0, 9.0, 0.5], [7.0, 3.0, 1.0, -2.0]])
    logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
    ent = TFTNetV2._head_entropy(logp, mask, normalize=True)
    p3 = torch.softmax(torch.tensor([2.0, -1.0, 0.5]), -1)       # row 0: three valid options
    p1 = torch.tensor([1.0])                                      # row 1: a single valid option
    assert torch.allclose(ent[0], torch.tensor([-(p3 * p3.log()).sum() / math.log(3)]), atol=1e-5)
    assert ent[1].item() == pytest.approx(0.0)
    uniform = torch.log_softmax(torch.tensor([[0.0, 0.0, -1e9, 0.0]]), -1)
    assert TFTNetV2._head_entropy(uniform, mask[:1], normalize=True).item() == pytest.approx(1.0)
    assert TFTNetV2._head_entropy(logp[:1], mask[:1], normalize=False).item() == pytest.approx(
        ent[0].item() * math.log(3), rel=1e-5)
    assert 0.0 <= float(ent[0]) < 1.0


def test_fresh_policy_is_near_uniform() -> None:
    """Gain sqrt(2) on the action-type head made one random action dominant from step one."""
    from tft_rl.config import ModelConfig
    from tft_rl.data_pipeline.feature_extractor import OBS_DIM, unflatten_obs
    from tft_rl.models.tft_net import NEG_INF
    from tft_rl.sim.masking import MaskView, ShopView, UnitView, compute_masks

    torch.manual_seed(0)
    model = TFTNetV2(ModelConfig()).eval()
    rng = np.random.default_rng(0)
    obs = {k: torch.from_numpy(np.ascontiguousarray(v))
           for k, v in unflatten_obs(rng.random((16, OBS_DIM), dtype=np.float32)).items()}
    units = [UnitView(i, 1, 0, True) for i in range(3)] + [UnitView(9, 1, 0, False)]
    view = MaskView(gold=20, level=5, units=units, bench_free=8,
                    shop=[ShopView(1, 1), ShopView(2, 2), ShopView(3, 3), ShopView(-1, 0), ShopView(-1, 0)],
                    item_bench=[0, 1] + [-1] * 8)
    m = compute_masks(view)
    mask = torch.from_numpy(np.repeat(m.type_mask[None], 16, 0))
    with torch.no_grad():
        feat, _, _ = model.backbone(obs, torch.zeros(16, model.d), torch.ones(16))
        probs = torch.softmax(model.head_type(feat).masked_fill(~mask, NEG_INF), -1)
    assert torch.allclose(probs, probs[0].expand_as(probs), atol=2e-3)
    valid = mask[0].sum().item()
    assert torch.allclose(probs[0, mask[0]], torch.full((valid,), 1.0 / valid), atol=5e-3)


# -- curriculum controller -----------------------------------------------------------------------
def _curriculum_trainer(tmp_path, **ppo):  # noqa: ANN001
    patch_path = build_synthetic_patch_data().save(tmp_path / "patch_set99.json")
    overrides = {
        "device": "cpu", "data.patch_file": str(patch_path), "env.n_envs": 1, "env.seed": 1,
        "ppo.checkpoint_every": "0", "ppo.eval_every": "0", "ppo.curriculum": True,
        "ppo.curriculum_start": 1.0, "ppo.curriculum_end": 0.0, "ppo.curriculum_step": 0.5,
        "ppo.curriculum_back": 0.25, "ppo.curriculum_window": 8, "ppo.curriculum_min_episodes": 4,
        "ppo.curriculum_check_every": 1, "ppo.curriculum_patience": 0,
        **{f"ppo.{k}": str(v) for k, v in ppo.items()},
    }
    trainer = build_trainer(load_config("configs/smoke.yaml", overrides), torch.device("cpu"))
    trainer.update_idx = 1                   # the check runs on multiples of check_every
    return trainer


def test_curriculum_promotes_demotes_and_discounts_league_seats(tmp_path) -> None:
    trainer = _curriculum_trainer(tmp_path)
    env = trainer.pool.workers[0].env
    assert trainer.bot_idle == 1.0 and env.bot_idle_prob == 1.0
    no_league = np.zeros(4)

    trainer._update_curriculum(np.array([1, 1, 2, 1]), no_league)          # winning -> harder
    assert trainer.bot_idle == pytest.approx(0.5) and env.bot_idle_prob == pytest.approx(0.5)

    trainer._update_curriculum(np.array([7, 8, 8, 8]), no_league)          # losing -> easier
    assert trainer.bot_idle == pytest.approx(0.75)

    # 4th place behind 6 league seats is a win: 4 - 6 / 2 = 1.0
    trainer._update_curriculum(np.array([4, 4, 4, 4]), np.full(4, 6))
    assert trainer.bot_idle == pytest.approx(0.25)

    trainer._update_curriculum(np.array([3, 4, 3, 4]), no_league)          # in between -> hold
    assert trainer.bot_idle == pytest.approx(0.25)
    trainer.close()


def test_curriculum_waits_for_patience_and_enough_games(tmp_path) -> None:
    trainer = _curriculum_trainer(tmp_path, curriculum_patience=3, curriculum_min_episodes=4)
    trainer._update_curriculum(np.array([1, 1]), np.zeros(2))              # too few games
    assert trainer.bot_idle == 1.0
    trainer._update_curriculum(np.array([1, 1, 1, 1]), np.zeros(4))        # patience not over
    assert trainer.bot_idle == 1.0
    trainer.update_idx = 4
    trainer._update_curriculum(np.array([1, 1, 1, 1]), np.zeros(4))
    assert trainer.bot_idle == pytest.approx(0.5)
    trainer.close()


def test_curriculum_disabled_keeps_static_idle_share(tmp_path) -> None:
    patch_path = build_synthetic_patch_data().save(tmp_path / "patch_set99.json")
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": str(patch_path), "env.n_envs": 1,
        "env.bot_idle_prob": 0.4, "ppo.checkpoint_every": "0", "ppo.eval_every": "0",
    })
    trainer = build_trainer(cfg, torch.device("cpu"))
    assert trainer.pool.workers[0].env.bot_idle_prob == pytest.approx(0.4)
    trainer._update_curriculum(np.array([1, 1, 1, 1]), np.zeros(4))
    assert trainer.bot_idle == pytest.approx(0.4)
    trainer.close()


def test_evaluation_always_uses_full_strength_bots(monkeypatch) -> None:  # noqa: ANN001
    import tft_rl.training.evaluator as ev
    from tft_rl.config import ModelConfig

    seen: dict[str, float] = {}

    def stop(config, patch_path, surrogate_path, seed, n_envs=None):  # noqa: ANN001
        seen.update(idle=config.env.bot_idle_prob, league=config.env.league_fraction)
        raise RuntimeError("captured")

    monkeypatch.setattr(ev, "build_env_fns", stop)
    cfg = load_config("configs/smoke.yaml", {"env.bot_idle_prob": 0.8, "env.league_fraction": 0.5})
    with pytest.raises(RuntimeError, match="captured"):
        ev.evaluate_agent(TFTNetV2(ModelConfig()), cfg, "unused", None, 1, "cpu")
    assert seen == {"idle": 0.0, "league": 0.0}


def test_training_runs_with_curriculum_and_logs_it(tmp_path) -> None:
    """Two PPO updates through the process pool with the curriculum on (broadcast + CSV)."""
    patch_path = build_synthetic_patch_data().save(tmp_path / "patch_set99.json")
    log_csv = tmp_path / "log.csv"
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": str(patch_path), "env.n_envs": 2, "env.seed": 2,
        "ppo.curriculum": True, "ppo.checkpoint_dir": str(tmp_path / "ppo"), "ppo.log_csv": str(log_csv),
        "ppo.checkpoint_every": 1, "ppo.eval_every": 1, "ppo.eval_games": 1,
        "ppo.curriculum_check_every": 1, "ppo.curriculum_min_episodes": 1, "ppo.curriculum_patience": 0,
    })
    trainer = build_trainer(cfg, torch.device("cpu"))
    trainer.train(2)
    assert 0.0 <= trainer.bot_idle <= 1.0
    header = log_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[-1] == "bot_idle"
    rows = log_csv.read_text(encoding="utf-8").splitlines()[1:]
    assert len(rows) == 2 and all(float(r.split(",")[-1]) == trainer.bot_idle for r in rows)
    saved = torch.load(tmp_path / "ppo" / "latest.pt", map_location="cpu", weights_only=False)
    assert saved["bot_idle"] == trainer.bot_idle
    trainer.close()
