"""Behavior cloning from the heuristic bots: a warm start for PPO.

PPO from scratch barely beats random play against full-strength bots (random / PASS place
8.0, the bots ~4.5), so the policy is first trained to imitate a bot playing seat 0:

1. :func:`collect_demos` plays seat 0 with a :class:`BotPolicy` in the ordinary
   environment (full-strength opponents) and records what the learner would see: the
   observation, the masks conditioned on the chosen action (as the PPO buffer stores them),
   the action, ``is_new_round``, the reward and the aux labels.
2. :class:`BCTrainer` minimises ``-log pi(a | s)`` of the three autoregressive heads, plus
   the value head on Monte-Carlo dual-gamma returns and the aux heads, so PPO starts with
   a critic that matches the cloned policy.

The GRU state is updated once per round.  Like the PPO update (which uses the hidden state
stored at rollout time), BC trains with detached hidden states; they are recomputed with
the current weights at the start of every epoch (:func:`recompute_hidden`).
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tft_rl.config import Config
from tft_rl.data_pipeline.feature_extractor import OBS_DIM, unflatten_obs
from tft_rl.models.tft_net import TFTNetV2, two_hot_encode

log = logging.getLogger(__name__)


# -- demonstrations ------------------------------------------------------------------------------
@dataclass
class Demos:
    obs: np.ndarray            # [N, OBS_DIM] float16
    type_mask: np.ndarray      # [N, 13] bool
    src_mask: np.ndarray       # [N, 35] bool, row of the chosen type
    dst_mask: np.ndarray       # [N, 49] bool, row of the chosen src
    actions: np.ndarray        # [N, 3] int64
    is_new: np.ndarray         # [N] bool, first decision of a round (and of an episode)
    episode: np.ndarray        # [N] int64, contiguous per episode
    rewards: np.ndarray        # [N] float32, environment reward of seat 0
    combat: np.ndarray         # [N] int8, 0/1 combat result resolved by this step, -1 none
    place: np.ndarray          # [N] int8, final placement - 1 of the episode
    bot: np.ndarray            # [N] int8, index into ``bot_names``
    bot_names: tuple[str, ...] = ()

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @property
    def n_episodes(self) -> int:
        return int(np.unique(self.episode).size)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "bot_names"}
        np.savez(path, bot_names=np.asarray(self.bot_names), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Demos":
        with np.load(path, allow_pickle=False) as z:
            kw = {f.name: z[f.name] for f in fields(cls) if f.name != "bot_names"}
            return cls(bot_names=tuple(str(b) for b in z["bot_names"]), **kw)

    @classmethod
    def concat(cls, parts: list["Demos"]) -> "Demos":
        out: dict[str, Any] = {}
        offset = 0
        episodes = []
        for d in parts:
            episodes.append(d.episode + offset)
            offset += int(d.episode.max()) + 1 if len(d) else 0
        for f in fields(cls):
            if f.name == "bot_names":
                continue
            out[f.name] = np.concatenate(episodes) if f.name == "episode" else \
                np.concatenate([getattr(d, f.name) for d in parts])
        return cls(bot_names=parts[0].bot_names, **out)

    def split(self, val_fraction: float, seed: int = 0) -> tuple["Demos", "Demos"]:
        """Split by whole episodes."""
        eps = np.unique(self.episode)
        rng = np.random.default_rng(seed)
        n_val = max(1, int(round(len(eps) * val_fraction))) if val_fraction > 0 else 0
        val_eps = set(rng.choice(eps, size=n_val, replace=False).tolist()) if n_val else set()
        is_val = np.isin(self.episode, list(val_eps))
        return self._take(~is_val), self._take(is_val)

    def _take(self, sel: np.ndarray) -> "Demos":
        kw = {f.name: getattr(self, f.name)[sel] for f in fields(self) if f.name != "bot_names"}
        return Demos(bot_names=self.bot_names, **kw)


def _collect_worker(args: tuple) -> Demos:
    """Play ``games`` episodes with a bot in seat 0 (runs in a worker process)."""
    cfg, patch_path, surrogate_path, bots, games, seed, worker = args
    from tft_rl.sim.bots import BotPolicy
    from tft_rl.sim.vec_env import make_env

    torch.set_num_threads(1)
    env_cfg = cfg.env.model_copy(update={"league_fraction": 0.0, "bot_idle_prob": 0.0})
    env = make_env(cfg.model_copy(update={"env": env_cfg}), patch_path, surrogate_path, seed)
    rec: dict[str, list] = {k: [] for k in (
        "obs", "type_mask", "src_mask", "dst_mask", "actions", "is_new", "episode", "rewards",
        "combat", "place", "bot")}
    for g in range(games):
        bot_idx = (worker + g) % len(bots)
        obs, _ = env.reset(seed=seed + g)
        bot = BotPolicy(bots[bot_idx], env.patch, env.fx, seed=seed + g)
        is_new, done, start = True, False, len(rec["actions"])
        info: dict[str, Any] = {}
        while not done:
            m = env.action_masks(0)
            a = bot.act(env.players[0], m, env.stage)
            rec["obs"].append(np.asarray(obs, dtype=np.float16))
            rec["type_mask"].append(m.type_mask.copy())
            rec["src_mask"].append(m.src_mask[a[0]].copy())
            rec["dst_mask"].append(m.dst_mask[a[1]].copy())
            rec["actions"].append(a)
            rec["is_new"].append(is_new)
            rec["episode"].append(g)
            rec["bot"].append(bot_idx)
            obs, reward, done, info = env.step(a)
            rec["rewards"].append(reward)
            cw = info.get("combat_win")
            rec["combat"].append(-1 if cw is None else int(bool(cw)))
            is_new = bool(info.get("is_new_round"))
        placement = int(info.get("placement") or env.players[0].placement or 8)
        rec["place"].extend([placement - 1] * (len(rec["actions"]) - start))
    return Demos(
        obs=np.stack(rec["obs"]), type_mask=np.stack(rec["type_mask"]).astype(bool),
        src_mask=np.stack(rec["src_mask"]).astype(bool), dst_mask=np.stack(rec["dst_mask"]).astype(bool),
        actions=np.asarray(rec["actions"], dtype=np.int64), is_new=np.asarray(rec["is_new"], dtype=bool),
        episode=np.asarray(rec["episode"], dtype=np.int64), rewards=np.asarray(rec["rewards"], dtype=np.float32),
        combat=np.asarray(rec["combat"], dtype=np.int8), place=np.asarray(rec["place"], dtype=np.int8),
        bot=np.asarray(rec["bot"], dtype=np.int8), bot_names=tuple(bots),
    )


def collect_demos(cfg: Config, patch_path: str, surrogate_path: Optional[str], bots: list[str],
                  n_games: int, n_workers: int = 8, seed: int = 50_000) -> Demos:
    """Bot-in-seat-0 demonstrations from ``n_games`` full-strength lobbies."""
    n_workers = max(1, min(n_workers, n_games))
    per = [n_games // n_workers + (1 if i < n_games % n_workers else 0) for i in range(n_workers)]
    jobs = [(cfg, patch_path, surrogate_path, list(bots), per[i], seed + 100_000 * i, i)
            for i in range(n_workers) if per[i] > 0]
    if len(jobs) == 1:
        parts = [_collect_worker(jobs[0])]
    else:
        with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_collect_worker, jobs))
    return Demos.concat(parts)


def mc_returns(d: Demos, gamma_intra: float, gamma_inter: float) -> np.ndarray:
    """Discounted returns with the dual gamma of the PPO critic (``gamma_inter`` across rounds)."""
    ret = np.zeros(len(d), dtype=np.float32)
    acc = 0.0
    for t in range(len(d) - 1, -1, -1):
        last = t == len(d) - 1 or d.episode[t + 1] != d.episode[t]
        if last:
            acc = 0.0
        else:
            acc *= gamma_inter if d.is_new[t + 1] else gamma_intra
        acc = float(d.rewards[t]) + acc
        ret[t] = acc
    return ret


# -- hidden states -------------------------------------------------------------------------------
def _obs_batch(obs: np.ndarray, idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    flat = obs[idx].astype(np.float32)
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in unflatten_obs(flat).items()}


@torch.no_grad()
def recompute_hidden(model: TFTNetV2, d: Demos, device: torch.device, batch: int = 2048) -> np.ndarray:
    """GRU input state of every step under ``model`` (what a rollout would store).

    The GRU advances only on ``is_new`` steps: a round's first step sees the state left by
    the previous round (zeros at the start of an episode), the other steps see the state
    produced at the round's first step.
    """
    was_training = model.training
    model.eval()
    d_model = model.cfg.d_model
    new_idx = np.flatnonzero(d.is_new)
    z = torch.empty(len(new_idx), d_model, device=device)
    for s in range(0, len(new_idx), batch):
        idx = new_idx[s:s + batch]
        z[s:s + len(idx)] = model.trunk(_obs_batch(d.obs, idx, device))[:, 0].float()
    # round j of every episode in lockstep
    ep_of_new = d.episode[new_idx]
    _, ep_pos = np.unique(ep_of_new, return_inverse=True)
    first = np.r_[True, ep_of_new[1:] != ep_of_new[:-1]]
    round_no = np.arange(len(new_idx)) - np.maximum.accumulate(np.where(first, np.arange(len(new_idx)), 0))
    h = torch.zeros(int(ep_pos.max()) + 1 if len(new_idx) else 0, d_model, device=device)
    h_prev = torch.zeros(len(new_idx), d_model, device=device)   # state entering each new round
    h_after = torch.zeros(len(new_idx), d_model, device=device)  # state produced by it
    for j in range(int(round_no.max()) + 1 if len(new_idx) else 0):
        sel = np.flatnonzero(round_no == j)
        rows = torch.from_numpy(ep_pos[sel]).to(device)
        sel_t = torch.from_numpy(sel).to(device)
        h_prev[sel_t] = h[rows]
        h[rows] = model.gru(z[sel_t], h[rows]).float()
        h_after[sel_t] = h[rows]
    # map every step to its round's first step
    round_of_step = np.cumsum(d.is_new) - 1
    hidden = torch.where(
        torch.from_numpy(d.is_new).to(device)[:, None],
        h_prev[torch.from_numpy(round_of_step).to(device)],
        h_after[torch.from_numpy(round_of_step).to(device)],
    )
    if was_training:
        model.train()
    return hidden.cpu().numpy().astype(np.float32)


# -- training ------------------------------------------------------------------------------------
@dataclass
class BCStats:
    epoch: int
    loss: float
    nll: float
    v_loss: float
    type_acc: float
    action_acc: float
    val_nll: float = float("nan")
    val_type_acc: float = float("nan")
    val_action_acc: float = float("nan")


class BCTrainer:
    """Supervised training of :class:`TFTNetV2` on :class:`Demos`."""

    def __init__(self, model: TFTNetV2, cfg: Config, device: torch.device, lr: float = 3e-4,
                 batch_size: int = 512, vf_coef: float = 0.5, weight_decay: float = 1e-4,
                 log_fn: Callable[[str], None] = log.info) -> None:
        self.model, self.cfg, self.device = model, cfg, device
        self.batch_size, self.vf_coef = batch_size, vf_coef
        self.log = log_fn
        groups = model.param_groups()
        self.optimizer = torch.optim.AdamW(
            [{"params": g["params"], "lr": lr * g.get("lr_scale", 1.0)} for g in groups],
            weight_decay=weight_decay, eps=1e-5,
        )
        self.base_lrs = [g["lr"] for g in self.optimizer.param_groups]

    def _forward(self, d: Demos, hidden: np.ndarray, returns: np.ndarray, idx: np.ndarray) -> dict:
        dev = self.device
        obs = _obs_batch(d.obs, idx, dev)
        a = torch.from_numpy(d.actions[idx]).to(dev)
        out = self.model.evaluate(
            obs, torch.from_numpy(hidden[idx]).to(dev),
            torch.from_numpy(d.is_new[idx].astype(np.float32)).to(dev),
            a[:, 0], a[:, 1], a[:, 2],
            torch.from_numpy(d.type_mask[idx]).to(dev), torch.from_numpy(d.src_mask[idx]).to(dev),
            torch.from_numpy(d.dst_mask[idx]).to(dev),
        )
        nll = -out.logp.float()
        p = self.cfg.ppo
        v_loss = F.cross_entropy(out.value_logits.float(),
                                 two_hot_encode(torch.from_numpy(returns[idx]).to(dev), self.cfg.model))
        loss = nll.mean() + self.vf_coef * v_loss
        combat = torch.from_numpy(d.combat[idx].astype(np.int64)).to(dev)
        if (combat >= 0).any():
            c = combat >= 0
            loss = loss + p.aux_combat_coef * F.binary_cross_entropy_with_logits(
                out.aux_combat.float()[c], combat[c].float())
        place = torch.from_numpy(d.place[idx].astype(np.int64)).to(dev)
        loss = loss + p.aux_place_coef * F.cross_entropy(out.aux_place.float(), place)
        with torch.no_grad():
            type_ok = out.type_logp_all.argmax(-1) == a[:, 0]
            src_ok = torch.where(out.needs_src, out.src_logp_all.argmax(-1) == a[:, 1], torch.ones_like(type_ok))
            dst_ok = torch.where(out.needs_dst, out.dst_logp_all.argmax(-1) == a[:, 2], torch.ones_like(type_ok))
        return {"loss": loss, "nll": nll.mean(), "v_loss": v_loss,
                "type_ok": type_ok.float().sum(), "action_ok": (type_ok & src_ok & dst_ok).float().sum()}

    @torch.no_grad()
    def validate(self, d: Demos, returns: np.ndarray) -> dict[str, float]:
        self.model.eval()
        hidden = recompute_hidden(self.model, d, self.device)
        tot = {"nll": 0.0, "type_ok": 0.0, "action_ok": 0.0}
        for s in range(0, len(d), self.batch_size * 4):
            idx = np.arange(s, min(s + self.batch_size * 4, len(d)))
            r = self._forward(d, hidden, returns, idx)
            tot["nll"] += float(r["nll"]) * len(idx)
            tot["type_ok"] += float(r["type_ok"])
            tot["action_ok"] += float(r["action_ok"])
        n = max(len(d), 1)
        return {"nll": tot["nll"] / n, "type_acc": tot["type_ok"] / n, "action_acc": tot["action_ok"] / n}

    def train(self, train: Demos, val: Optional[Demos], epochs: int,
              on_epoch: Optional[Callable[[BCStats], None]] = None) -> list[BCStats]:
        # as in the PPO update: ID-token dropout is a surrogate regularizer and would hide
        # which champion the bot is buying, so it is off while cloning
        saved = self.model.unit_encoder.id_token_dropout
        self.model.unit_encoder.id_token_dropout = 0.0
        try:
            return self._train(train, val, epochs, on_epoch)
        finally:
            self.model.unit_encoder.id_token_dropout = saved

    def _train(self, train: Demos, val: Optional[Demos], epochs: int,
               on_epoch: Optional[Callable[[BCStats], None]]) -> list[BCStats]:
        p = self.cfg.ppo
        ret_tr = mc_returns(train, p.gamma_intra, p.gamma_inter)
        ret_va = mc_returns(val, p.gamma_intra, p.gamma_inter) if val is not None and len(val) else None
        history: list[BCStats] = []
        steps_per_epoch = math.ceil(len(train) / self.batch_size)
        total = epochs * steps_per_epoch
        step = 0
        for epoch in range(1, epochs + 1):
            hidden = recompute_hidden(self.model, train, self.device)
            self.model.train()
            perm = np.random.permutation(len(train))
            agg = {"loss": 0.0, "nll": 0.0, "v_loss": 0.0, "type_ok": 0.0, "action_ok": 0.0}
            for s in range(0, len(train), self.batch_size):
                idx = np.sort(perm[s:s + self.batch_size])
                # cosine decay to 10% of the base rate
                scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(total, 1)))
                for g, base in zip(self.optimizer.param_groups, self.base_lrs):
                    g["lr"] = base * scale
                r = self._forward(train, hidden, ret_tr, idx)
                self.optimizer.zero_grad(set_to_none=True)
                r["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                step += 1
                for k in ("loss", "nll", "v_loss"):
                    agg[k] += float(r[k].detach()) * len(idx)
                agg["type_ok"] += float(r["type_ok"])
                agg["action_ok"] += float(r["action_ok"])
            n = len(train)
            st = BCStats(epoch, agg["loss"] / n, agg["nll"] / n, agg["v_loss"] / n,
                         agg["type_ok"] / n, agg["action_ok"] / n)
            if ret_va is not None:
                v = self.validate(val, ret_va)
                st.val_nll, st.val_type_acc, st.val_action_acc = v["nll"], v["type_acc"], v["action_acc"]
            self.log(f"bc epoch {epoch}/{epochs} loss={st.loss:.3f} nll={st.nll:.3f} v={st.v_loss:.3f} "
                     f"type_acc={st.type_acc:.1%} act_acc={st.action_acc:.1%} | val nll={st.val_nll:.3f} "
                     f"type_acc={st.val_type_acc:.1%} act_acc={st.val_action_acc:.1%}")
            history.append(st)
            if on_epoch is not None:
                on_epoch(st)
        return history


__all__ = ["Demos", "collect_demos", "mc_returns", "recompute_hidden", "BCTrainer", "BCStats", "OBS_DIM"]
