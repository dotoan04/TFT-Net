"""Baselines for seat 0 against full-strength heuristic bots (no idle bots, no league).

Seat 0 is played by: a heuristic bot (tempo / fast8 / hyper_roll), uniform-random valid
actions, or always-PASS.  Optional --fair makes the agent's combat use the same mean win
probability as the bots (instead of the pessimistic safe_win_prob).

Usage: ./py tools/baseline_seat0.py --games 32 [--fair]
"""
from __future__ import annotations

import argparse
import random

import numpy as np

from tft_rl.cli._common import resolve
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.constants import ACT_PASS
from tft_rl.sim.bots import BotPolicy
from tft_rl.sim.vec_env import make_env


def random_action(rng: random.Random, m) -> tuple[int, int, int]:  # noqa: ANN001
    types = np.flatnonzero(m.type_mask)
    t = int(rng.choice(types.tolist()))
    srcs = np.flatnonzero(m.src_mask[t])
    s = int(rng.choice(srcs.tolist())) if srcs.size else 0
    dsts = np.flatnonzero(m.dst_mask[s]) if srcs.size else np.array([])
    d = int(rng.choice(dsts.tolist())) if dsts.size else 0
    return t, s, d


def play(cfg, patch_path, sur, policy: str, games: int, fair: bool) -> list[int]:  # noqa: ANN001
    env_cfg = cfg.env.model_copy(update={"league_fraction": 0.0, "bot_idle_prob": 0.0})
    cfg = cfg.model_copy(update={"env": env_cfg})
    env = make_env(cfg, patch_path, sur, seed=4242)
    if fair:
        orig = env._match_probs

        def fair_probs(arrays, alive, pairs, a_is, b_is):  # noqa: ANN001, ANN202
            return orig(arrays, alive, pairs, [False] * len(a_is), [False] * len(b_is))
        env._match_probs = fair_probs
    rng = random.Random(7)
    placements = []
    for g in range(games):
        env.reset(seed=10_000 + g)
        bot = BotPolicy(policy, env.patch, env.fx, seed=g) if policy in ("tempo", "fast8", "hyper_roll") else None
        done, steps = False, 0
        while not done and steps < 20_000:
            m = env.action_masks(0)
            p = env.players[0]
            if bot is not None:
                a = bot.act(p, m, env.stage)
            elif policy == "random":
                a = random_action(rng, m)
            else:  # pass (augment picks still need a choice: take a random valid one)
                a = (ACT_PASS, 0, 0) if m.type_mask[ACT_PASS] else random_action(rng, m)
            _o, _r, done, info = env.step(a)
            steps += 1
        placements.append(int(env.players[0].placement or 0))
    return placements


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--fair", action="store_true")
    ap.add_argument("--policies", default="tempo,fast8,hyper_roll,random,pass")
    a = ap.parse_args()
    cfg = resolve(argparse.Namespace(config="configs/default.yaml", overrides=[], device="cpu", seed=1))
    trainer = build_trainer(cfg, __import__("torch").device("cpu"))
    for pol in a.policies.split(","):
        pl = np.asarray(play(cfg, trainer.patch_path, trainer.surrogate_path, pol, a.games, a.fair))
        print(f"{pol:<11s} fair={a.fair!s:<5} avg={pl.mean():.2f} top4={np.mean(pl <= 4):.0%} "
              f"win={np.mean(pl == 1):.0%}  {sorted(pl.tolist())}", flush=True)


if __name__ == "__main__":
    main()
