"""What does a checkpoint actually do against the heuristic bots?  (bots only)

Usage: ./py tools/diag_policy.py <checkpoint.pt> [--games 6] [--stochastic]   (default: greedy, to show the collapse)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from tft_rl.cli._common import pick_device, resolve
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.constants import ACTION_NAMES, NUM_ACT_TYPES
from tft_rl.data_pipeline.feature_extractor import unflatten_obs
from tft_rl.models.tft_net import NEG_INF
from tft_rl.sim.vec_env import SyncEnvPool, build_env_fns


def board_power(fx, p) -> float:
    tot = 0.0
    for _, u in p.board_units():
        tot += fx.unit_power(u.champ_idx, u.star, u.items, np.zeros(7, dtype=np.float32))
    return tot


def diagnose(ckpt: str, games: int, device: str, stochastic: bool) -> None:
    cfg = resolve(argparse.Namespace(config="configs/default.yaml", overrides=["env.n_envs=1"],
                                     device=device, seed=1234))
    trainer = build_trainer(cfg, pick_device(device))
    trainer.load(ckpt)
    model = trainer.model.eval()
    pool = SyncEnvPool(build_env_fns(cfg, trainer.patch_path, None, 777, n_envs=1))
    env = pool.workers[0].env
    fx = env.fx
    dev = torch.device(device)
    hidden = torch.zeros(1, cfg.model.d_model, device=dev)

    hist: Counter = Counter()
    valid_cnt: Counter = Counter()
    probs: list[np.ndarray] = []
    by_stage: dict = defaultdict(lambda: defaultdict(list))
    placements, finals = [], []
    for _g in range(games):
        obs, masks, infos = pool.reset()
        is_new = np.ones(1, dtype=bool)
        hidden.zero_()
        done, steps = False, 0
        while not done and steps < 50_000:
            with torch.no_grad():
                obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev)
                         for k, v in unflatten_obs(obs).items()}
                tm = torch.from_numpy(masks["type_mask"]).to(dev)
                sm = torch.from_numpy(masks["src_mask"]).to(dev)
                dm = torch.from_numpy(masks["dst_mask"]).to(dev)
                new_t = torch.from_numpy(is_new.astype(np.float32)).to(dev)
                feat, hidden, seq = model.backbone(obs_t, hidden, new_t)
                logits = model.head_type(feat).masked_fill(~tm.bool(), NEG_INF)
                probs.append(F.softmax(logits.float(), -1)[0].cpu().numpy())
                a_t, a_s, a_d, _lp, _h, _v = model.act(
                    obs_t, hidden, new_t, tm, sm, dm, deterministic=not stochastic)
            for t in range(NUM_ACT_TYPES):
                if masks["type_mask"][0, t]:
                    valid_cnt[t] += 1
            hist[int(a_t[0])] += 1
            action = np.asarray([[int(a_t[0]), int(a_s[0]), int(a_d[0])]])
            obs, _r, dones, masks, infos = pool.step(action)
            info = infos[0]
            is_new = np.asarray([bool(info.get("is_new_round"))])
            done = bool(dones[0])
            steps += 1
            if info.get("is_new_round") or done:
                agent = env.players[0]
                bots = [p for p in env.players[1:] if p.alive]
                st = env.stage
                if st >= 2:
                    s = by_stage[st]
                    s["agent_level"].append(agent.level)
                    s["bot_level"].append(np.mean([p.level for p in bots]))
                    s["agent_gold"].append(agent.gold)
                    s["bot_gold"].append(np.mean([p.gold for p in bots]))
                    s["agent_board"].append(len(agent.board_units()))
                    s["bot_board"].append(np.mean([len(p.board_units()) for p in bots]))
                    s["agent_stars"].append(sum(u.star for _, u in agent.board_units()))
                    s["bot_stars"].append(np.mean([sum(u.star for _, u in p.board_units()) for p in bots]))
                    s["agent_power"].append(board_power(fx, agent))
                    s["bot_power"].append(np.mean([board_power(fx, p) for p in bots]))
                    s["agent_hp"].append(agent.hp)
                    if info.get("combat_win") is not None:
                        s["win"].append(float(bool(info["combat_win"])))
        p = env.players[0]
        placements.append(info.get("placement"))
        finals.append((env.stage, p.level, p.gold, p.hp))

    mode = "sampled" if stochastic else "greedy"
    total = max(1, sum(hist.values()))
    print(f"\n=== {ckpt}  mode={mode}  games={games}  placements={placements}")
    print(f"    final (stage, level, gold, hp): {finals}")
    print("    stage | lvl a/b | gold a/b | board a/b | stars a/b | power a/b | a.hp | win%")
    for st in sorted(by_stage):
        s = by_stage[st]
        m = lambda k: np.mean(s[k]) if s[k] else float("nan")  # noqa: E731
        win = f"{100 * m('win'):3.0f}" if s["win"] else "  -"
        print(f"      {st}   | {m('agent_level'):4.1f}/{m('bot_level'):4.1f} | {m('agent_gold'):5.1f}/{m('bot_gold'):4.1f} "
              f"| {m('agent_board'):4.1f}/{m('bot_board'):4.1f} | {m('agent_stars'):4.1f}/{m('bot_stars'):4.1f} "
              f"| {m('agent_power'):6.0f}/{m('bot_power'):6.0f} | {m('agent_hp'):4.0f} | {win}  (n={len(s['agent_level'])})")
    print(f"    action mix ({mode}) and P(action | valid):")
    for t in range(NUM_ACT_TYPES):
        v = valid_cnt[t]
        print(f"      {ACTION_NAMES[t]:<14s} share={hist[t] / total:6.1%}   P={hist[t] / v if v else float('nan'):6.1%}"
              f"  (valid {v})")
    pr = np.mean(probs, axis=0)
    print("    mean P(type) at decision time: " + " ".join(
        f"{ACTION_NAMES[t][:6]}={pr[t]:.1%}" for t in range(NUM_ACT_TYPES) if pr[t] > 0.0005))
    pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    for c in a.ckpts:
        diagnose(c, a.games, a.device, a.stochastic)
