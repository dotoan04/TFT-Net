"""Dual-Gamma Maskable PPO for TFT-Net v2 (league self-play, AMP, checkpoint / resume).

Two discount factors are used inside GAE: ``gamma_intra`` for consecutive actions within the
same planning phase and ``gamma_inter`` whenever the next observation starts a new round.
"""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tft_rl.models.tft_net import NEG_INF, PolicyOutput, TFTNetV2, policy_kl, two_hot_encode

from tft_rl.config import Config
from tft_rl.data_pipeline.feature_extractor import OBS_DIM, unflatten_obs
from tft_rl.data_pipeline.patch_schema import PatchData
from tft_rl.sim.vec_env import EnvPool, LeagueSeatPolicy, SubprocEnvPool, SyncEnvPool, build_env_fns
from tft_rl.training.evaluator import EvalResult, append_csv, evaluate_agent

log = logging.getLogger(__name__)


@dataclass
class UpdateStats:
    update: int
    step: int
    mean_reward: float
    avg_placement: float
    top4_rate: float
    episodes: int
    pg_loss: float
    v_loss: float
    entropy: float
    aux_combat: float
    aux_place: float
    clipfrac: float
    lr: float
    ent_coef: float
    sps: float
    eval_placement: float = float("nan")
    eval_top4: float = float("nan")
    eval_win: float = float("nan")
    eval_greedy_placement: float = float("nan")   # only with ppo.eval_mode == "both"
    kl_ref: float = 0.0          # KL(pi || reference policy), 0 without ppo.kl_ref
    bot_idle: float = 0.0        # curriculum: share of prep rounds the heuristic bots skip

    def as_row(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


def _float_heads(out: PolicyOutput) -> PolicyOutput:
    """fp32 copy of the per-head log-probabilities (they may be bf16 under autocast)."""
    return PolicyOutput(*[None] * 11, type_logp_all=out.type_logp_all.float(),
                        src_logp_all=out.src_logp_all.float(), dst_logp_all=out.dst_logp_all.float(),
                        needs_src=out.needs_src, needs_dst=out.needs_dst)


def _gumbel_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Sample from a categorical distribution via the Gumbel-max trick (one kernel pair)."""
    noise = torch.empty_like(logits).exponential_(1.0)
    return torch.argmax(logits - torch.log(noise), dim=-1)


class RolloutBuffer:
    """Fixed-size ``[T, N]`` rollout storage with the per-step hidden state and masks."""

    def __init__(self, t_steps: int, n_envs: int, obs_dim: int, d_model: int) -> None:
        self.t, self.n = t_steps, n_envs
        shape = (t_steps, n_envs)
        self.obs = np.zeros(shape + (obs_dim,), dtype=np.float32)
        self.hidden = np.zeros(shape + (d_model,), dtype=np.float32)
        self.is_new = np.zeros(shape, dtype=bool)
        self.actions = np.zeros(shape + (3,), dtype=np.int64)
        self.logp = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.dones = np.zeros(shape, dtype=bool)
        self.type_mask = np.zeros(shape + (13,), dtype=bool)
        self.src_mask = np.zeros(shape + (35,), dtype=bool)   # mask of the chosen action type
        self.dst_mask = np.zeros(shape + (49,), dtype=bool)
        self.combat_label = np.full(shape, -1, dtype=np.int64)     # 0 / 1, -1 == none
        self.place_label = np.full(shape, -1, dtype=np.int64)      # 0..7, -1 == unknown
        self.advantages = np.zeros(shape, dtype=np.float32)
        self.returns = np.zeros(shape, dtype=np.float32)

    def compute_gae(self, last_values: np.ndarray, last_is_new: np.ndarray, gamma_intra: float,
                    gamma_inter: float, lam: float) -> None:
        """Dual-gamma GAE: ``gamma_inter`` is used when the next step begins a new round."""
        last_gae = np.zeros(self.n, dtype=np.float64)
        for t in reversed(range(self.t)):
            if t == self.t - 1:
                next_values = last_values
                next_is_new = last_is_new
            else:
                next_values = self.values[t + 1]
                next_is_new = self.is_new[t + 1]
            gamma = np.where(next_is_new, gamma_inter, gamma_intra)
            nonterminal = 1.0 - self.dones[t].astype(np.float64)
            delta = self.rewards[t] + gamma * next_values * nonterminal - self.values[t]
            last_gae = delta + gamma * lam * nonterminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values


class CudaGraphActor:
    """TFT-Net backbone + value head captured in a CUDA graph for a fixed batch size.

    A 46-token forward launches ~150 tiny kernels; on a laptop GPU the launch overhead
    dominates (several ms).  Replaying a captured graph brings one batched inference step
    well below 2 ms.  The GRU hidden state lives in the static input buffer.
    """

    def __init__(self, model: TFTNetV2, n_envs: int, obs_dim: int, device: torch.device) -> None:
        self.model, self.n, self.device = model, n_envs, device
        self.obs = torch.zeros(n_envs, obs_dim, device=device)
        self.h = torch.zeros(n_envs, model.cfg.d_model, device=device)
        self.is_new = torch.zeros(n_envs, device=device)
        self._pinned = torch.empty(n_envs, obs_dim, pin_memory=True)
        model.eval()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.no_grad():
                feat, h_new, seq = model.backbone(unflatten_obs(self.obs), self.h, self.is_new)
                self.feat, self.seq = feat, seq
                self.value = model.value_from_logits(model.value_head(feat))
            self.h_new = h_new

    def _forward(self) -> None:
        with torch.no_grad():
            feat, h_new, _seq = self.model.backbone(unflatten_obs(self.obs), self.h, self.is_new)
            self.h.copy_(h_new)  # warm-up only: keeps the state consistent between replays

    def reset_state(self) -> None:
        self.h.zero_()

    @torch.no_grad()
    def mask_done(self, dones: np.ndarray) -> None:
        """Reset the hidden state of finished episodes (the pool auto-resets them)."""
        idx = torch.from_numpy(np.flatnonzero(dones)).to(self.device)
        if idx.numel():
            self.h[idx] = 0.0

    def _upload(self, obs: np.ndarray, is_new: np.ndarray) -> None:
        self._pinned.copy_(torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)))
        self.obs.copy_(self._pinned, non_blocking=True)
        self.is_new.copy_(torch.from_numpy(np.ascontiguousarray(is_new, dtype=np.float32)), non_blocking=True)

    def __call__(self, obs: np.ndarray, is_new: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """One batched inference step -> ``(feat [N, d], seq [N, 46, d])``; advances the GRU."""
        self._upload(obs, is_new)
        self.graph.replay()
        self.h.copy_(self.h_new)
        return self.feat, self.seq

    @property
    def hidden(self) -> torch.Tensor:
        return self.h

    @torch.no_grad()
    def values(self, obs: np.ndarray, is_new: np.ndarray) -> torch.Tensor:
        self._upload(obs, is_new)
        self.graph.replay()
        self.h.copy_(self.h_new)
        return self.value


class PPOTrainer:
    """Rollout collection (subprocess env pool + optional CUDA-graph actor) and PPO updates."""

    def __init__(
        self, cfg: Config, patch: PatchData, surrogate_path: Optional[str], device: torch.device | str,
        pool: Optional[EnvPool] = None, log_fn: Any = log.info, patch_path: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.patch = patch
        self.surrogate_path = surrogate_path
        self.device = torch.device(device)
        self.log = log_fn
        self.model = TFTNetV2(cfg.model).to(self.device)
        head_modules = ("head_type", "act_type_emb", "src_query", "key_owned", "key_shop", "key_item",
                        "dst_query", "hex_keys", "bench_key", "key_owned_dst")
        self._policy_params = [p for n, p in self.model.named_parameters() if n.split(".")[0] in head_modules]
        self._other_params = [p for n, p in self.model.named_parameters() if n.split(".")[0] not in head_modules]
        groups = self.model.param_groups()
        self.optimizer = torch.optim.AdamW(
            [{"params": g["params"], "lr": cfg.ppo.lr * g.get("lr_scale", 1.0)} for g in groups],
            eps=1e-5,
        )
        self.patch_path = patch_path or str(cfg.resolve_patch_path())
        if self.device.type == "cuda":
            torch.set_num_threads(min(4, torch.get_num_threads()))  # leave cores to the env workers
        self.pool = pool or self._make_pool()
        self._graph: Optional[CudaGraphActor] = None
        if self.cfg.ppo.cuda_graph and self.device.type == "cuda":
            self._graph = CudaGraphActor(self.model, self.pool.n_envs, OBS_DIM, self.device)
            # fp32 everywhere: the captured graph must produce the same log-probs as the update
            self._amp = False
        self.update_idx = 0
        self.total_steps = 0
        self.best_placement = 9.0           # worse than any placement (1..8)
        self.best_eval_mode = self._selection_mode()
        self.ref_model: Optional[TFTNetV2] = None
        if cfg.ppo.kl_ref:
            self.load_reference(cfg.ppo.kl_ref)
        # curriculum state: share of prep rounds the heuristic bots skip
        pc = cfg.ppo
        self.bot_idle = float(pc.curriculum_start) if pc.curriculum else float(cfg.env.bot_idle_prob)
        self._recent: deque[float] = deque(maxlen=max(pc.curriculum_window, 1))
        self._idle_changed_at = 0
        self.pool.set_idle(self.bot_idle)
        self._amp = cfg.ppo.amp and self.device.type == "cuda"
        self._last_obs: Optional[np.ndarray] = None
        self._last_masks: Optional[dict[str, np.ndarray]] = None
        self._hidden: Optional[torch.Tensor] = None
        self._is_new: Optional[np.ndarray] = None

    # -- setup --------------------------------------------------------------------------------
    def _make_pool(self) -> EnvPool:
        fns = build_env_fns(self.cfg, self.patch_path, self.surrogate_path, self.cfg.env.seed)
        if self.cfg.env.n_envs == 1:
            return SyncEnvPool(fns)
        return SubprocEnvPool(fns)

    def load_surrogate_backbone(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        state = payload["backbone"] if "backbone" in payload else None
        if state is None:
            from tft_rl.models.surrogate import SurrogateCombatNet

            net = SurrogateCombatNet(self.cfg.model)
            net.load_state_dict(payload["state_dicts"][0])
            state = net.export_backbone()
        self.model.load_surrogate_backbone(state)
        self.log(f"Loaded pretrained surrogate backbone from {path}")

    # -- checkpointing ----------------------------------------------------------------------
    def save(self, path: str | Path, name: str = "latest.pt") -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update": self.update_idx,
            "total_steps": self.total_steps,
            "best_placement": self.best_placement,
            "best_eval_mode": self.best_eval_mode,
            "bot_idle": self.bot_idle,
            "config": self.cfg.model_dump(),
            "rng": {
                "torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        out = path / name
        tmp = out.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(out)
        return out

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.update_idx = int(payload["update"])
        self.total_steps = int(payload["total_steps"])
        self.best_placement = float(payload.get("best_placement", 9.0))
        # checkpoints written before eval_mode existed were selected on greedy play
        if payload.get("best_eval_mode", "greedy") != self._selection_mode():
            self.log(f"best_placement {self.best_placement:.2f} was measured with "
                     f"{payload.get('best_eval_mode', 'greedy')} play: reset for {self._selection_mode()}")
            self.best_placement = 9.0
        if self.cfg.ppo.curriculum and "bot_idle" in payload:
            self.bot_idle = float(payload["bot_idle"])
            self.pool.set_idle(self.bot_idle)
        rng = payload.get("rng")
        if rng:
            torch.set_rng_state(rng["torch"].cpu() if isinstance(rng["torch"], torch.Tensor) else rng["torch"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])
        self.log(f"Resumed from {path} at update {self.update_idx}")

    # -- schedules -----------------------------------------------------------------------------
    def _progress(self) -> float:
        return min(1.0, self.update_idx / max(self.cfg.ppo.total_updates, 1))

    def _update_curriculum(self, placements: np.ndarray, league_counts: np.ndarray) -> None:
        """Adapt the share of idle bots to how well the learner does in its own lobbies.

        Every finished episode contributes ``placement - league_seats / 2``: league seats are
        frozen copies of the learner, so a lobby with ``k`` of them is expected to put the
        learner at ``1 + (k + 1) / 2`` and subtracting ``k / 2`` brings all lobbies onto the
        scale of a bot lobby.  The mean over the last ``curriculum_window`` episodes is compared
        with the two thresholds every ``curriculum_check_every`` updates.
        """
        pc = self.cfg.ppo
        if not pc.curriculum:
            return
        self._recent.extend(float(pl - k / 2.0) for pl, k in zip(placements, league_counts))
        waited = self.update_idx - self._idle_changed_at
        if (self.update_idx % max(pc.curriculum_check_every, 1) or waited < pc.curriculum_patience
                or len(self._recent) < pc.curriculum_min_episodes):
            return
        score = float(np.mean(self._recent))
        if score <= pc.curriculum_promote:
            new = max(pc.curriculum_end, self.bot_idle - pc.curriculum_step)
        elif score >= pc.curriculum_demote:
            new = min(pc.curriculum_start, self.bot_idle + pc.curriculum_back)
        else:
            return
        new = round(new, 6)
        if new != self.bot_idle:
            self.bot_idle = new
            self._idle_changed_at = self.update_idx
            self._recent.clear()           # judge the new difficulty on fresh games only
            self.pool.set_idle(new)
            self.log(f"curriculum: adjusted placement {score:.2f} -> bots idle in {new:.0%} of prep rounds")

    def _lr_factor(self) -> float:
        p = self.cfg.ppo
        final = p.lr_end / p.lr
        return final + (1.0 - final) * 0.5 * (1.0 + np.cos(np.pi * self._progress()))

    def _kl_coef(self) -> float:
        p = self.cfg.ppo
        return p.kl_coef_start + (p.kl_coef_end - p.kl_coef_start) * self._progress()

    def load_reference(self, path: str | Path) -> None:
        """Frozen copy of a checkpoint's policy for the KL penalty (``ppo.kl_ref``)."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        ref = TFTNetV2(self.cfg.model).to(self.device)
        ref.load_state_dict(payload["model"])
        ref.unit_encoder.id_token_dropout = 0.0
        self.ref_model = ref.eval().requires_grad_(False)
        self.log(f"KL reference policy loaded from {path}")

    def init_weights(self, path: str | Path) -> None:
        """Initialize the policy from a checkpoint's weights only (fresh optimizer and counters)."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.log(f"Initialized weights from {path}")

    def _ent_coef(self) -> float:
        p = self.cfg.ppo
        return p.ent_coef_start + (p.ent_coef_end - p.ent_coef_start) * self._progress()

    def _set_lr(self) -> float:
        factor = self._lr_factor()
        scales = [g.get("lr_scale", 1.0) for g in self.model.param_groups()]
        for group, scale in zip(self.optimizer.param_groups, scales):
            group["lr"] = self.cfg.ppo.lr * scale * factor
        return self.cfg.ppo.lr * factor

    # -- rollout -----------------------------------------------------------------------------
    def collect(self, buffer: RolloutBuffer) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """One rollout of ``[T, N]`` steps -> ``(placements, returns, steps/s, league seats)``.

        ``league seats`` holds, for every finished episode, how many of its seven opponents
        were league snapshots (the curriculum discounts them when judging a placement).
        """
        p = self.cfg.ppo
        n = self.pool.n_envs
        self.model.eval()
        if self._last_obs is None:
            obs, masks, infos = self.pool.reset()
            self._last_obs, self._last_masks = obs, masks
            is_new = np.ones(n, dtype=bool)
            if self._graph is not None:
                self._graph.reset_state()
            self._hidden = torch.zeros(n, self.cfg.model.d_model, device=self.device)
        obs, masks = self._last_obs, self._last_masks
        assert masks is not None
        is_new = self._is_new if self._is_new is not None else np.ones(n, dtype=bool)
        ep_steps: list[list[int]] = [[] for _ in range(n)]
        ep_rewards = np.zeros(n)
        finished: list[float] = []
        placements: list[int] = []
        league_counts: list[int] = []
        t0 = time.time()
        for t in range(buffer.t):
            h_in = self._graph.hidden.clone() if self._graph is not None else self._hidden
            actions, logp, values = self._act_with_logp(obs, masks, is_new)
            buffer.obs[t] = obs
            buffer.hidden[t] = h_in.float().cpu().numpy()
            buffer.is_new[t] = is_new
            buffer.actions[t] = actions
            buffer.logp[t] = logp
            buffer.values[t] = values
            buffer.type_mask[t] = masks["type_mask"]
            rows = np.arange(n)
            buffer.src_mask[t] = masks["src_mask"][rows, actions[:, 0]]
            buffer.dst_mask[t] = masks["dst_mask"][rows, actions[:, 1]]
            for i in range(n):
                ep_steps[i].append(t)
            obs, rewards, dones, masks, infos = self.pool.step(actions)
            buffer.rewards[t] = rewards
            buffer.dones[t] = dones
            ep_rewards += rewards
            if self._graph is not None:
                self._graph.mask_done(dones)
            else:
                self._hidden = torch.where(
                    torch.from_numpy(dones).to(self.device)[:, None], torch.zeros_like(self._hidden), self._hidden
                )
            for i, info in enumerate(infos):
                if info.get("combat_win") is not None:
                    buffer.combat_label[t, i] = int(bool(info["combat_win"]))
                if dones[i]:
                    pl = int(info["terminal_placement"]) - 1
                    placements.append(pl + 1)
                    league_counts.append(int(info.get("league_seats", 0)))
                    finished.append(float(ep_rewards[i]))
                    for tt in ep_steps[i]:
                        buffer.place_label[tt, i] = pl
                    ep_steps[i] = []
                    ep_rewards[i] = 0.0
            is_new = np.asarray([bool(i.get("is_new_round")) for i in infos])
        # bootstrap value for the state after the last stored step
        last_values = self._bootstrap_values(obs, is_new)
        self._last_obs, self._last_masks, self._is_new = obs, masks, is_new
        buffer.compute_gae(last_values, is_new, p.gamma_intra, p.gamma_inter, p.gae_lambda)
        finished_arr = np.asarray(finished, dtype=np.float64)
        return (np.asarray(placements), finished_arr, (buffer.t * n) / max(time.time() - t0, 1e-6),
                np.asarray(league_counts))

    @torch.no_grad()
    def _bootstrap_values(self, obs: np.ndarray, is_new: np.ndarray) -> np.ndarray:
        if self._graph is not None:
            return self._graph.values(obs, is_new).float().cpu().numpy()
        assert self._hidden is not None
        self.model.eval()
        last_obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
                      for k, v in unflatten_obs(obs).items()}
        _, _, _, value_logits = self.model(
            last_obs_t, self._hidden, torch.from_numpy(is_new.astype(np.float32)).to(self.device)
        )
        return self.model.value_from_logits(value_logits).float().cpu().numpy()

    @torch.no_grad()
    def _act_with_logp(self, obs: np.ndarray, masks: dict[str, np.ndarray], is_new: np.ndarray):
        """Sample masked actions; returns ``(actions [N,3], logp [N], values [N])``.

        The acting policy always runs in eval mode (set in :meth:`collect`), so the stored
        log-probs are exactly those recomputed by :meth:`TFTNetV2.evaluate`.
        """
        if self._graph is not None:
            feat, seq = self._graph(obs, is_new)
        else:
            assert self._hidden is not None
            obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
                     for k, v in unflatten_obs(obs).items()}
            feat, _, seq, _ = self.model(
                obs_t, self._hidden, torch.from_numpy(is_new.astype(np.float32)).to(self.device)
            )
        dev = self.device
        n = obs.shape[0]
        tm, sm, dm = self._stage_masks(masks)
        type_logits = self.model.head_type(feat).masked_fill(~tm.bool(), NEG_INF)
        a_t = _gumbel_argmax(type_logits)
        rows = torch.arange(n, device=dev)
        s_mask = sm[rows, a_t]
        s_logits = self.model.src_logits(feat, seq, a_t).masked_fill(~s_mask.bool(), NEG_INF)
        a_s = _gumbel_argmax(s_logits)
        d_mask = dm[rows, a_s]
        d_logits = self.model.dst_logits(feat, seq, a_t, a_s).masked_fill(~d_mask.bool(), NEG_INF)
        a_d = _gumbel_argmax(d_logits)
        logp = self.model.action_logp(feat, seq, a_t, a_s, a_d, tm, s_mask, d_mask)
        values = self.model.value_from_logits(self.model.value_head(feat))
        actions = torch.stack([a_t, a_s, a_d], dim=-1).cpu().numpy().astype(np.int64)
        return actions, logp.float().cpu().numpy(), values.float().cpu().numpy()

    def _stage_masks(self, masks: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upload the mask tables through pinned staging buffers (allocated once)."""
        dev = self.device
        if dev.type != "cuda":
            return (torch.from_numpy(masks["type_mask"]).to(dev), torch.from_numpy(masks["src_mask"]).to(dev),
                    torch.from_numpy(masks["dst_mask"]).to(dev))
        cache = getattr(self, "_mask_stage", None)
        if cache is None:
            cache = {
                k: (torch.empty(masks[k].shape, pin_memory=True), torch.empty(masks[k].shape, dtype=torch.bool, device=dev))
                for k in ("type_mask", "src_mask", "dst_mask")
            }
            self._mask_stage = cache
        out = []
        for k in ("type_mask", "src_mask", "dst_mask"):
            pinned, gpu = cache[k]
            src = torch.from_numpy(masks[k])
            pinned.copy_(src)
            gpu.copy_(pinned, non_blocking=True)
            out.append(gpu)
        return out[0], out[1], out[2]

    # -- update ---------------------------------------------------------------------------------
    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        self.model.train()
        # ID dropout is a surrogate-training regularizer: during PPO the acting and the
        # updated policy must see identical inputs, so it is disabled for the update.
        saved_dropout = self.model.unit_encoder.id_token_dropout
        self.model.unit_encoder.id_token_dropout = 0.0
        try:
            return self._update(buffer)
        finally:
            self.model.unit_encoder.id_token_dropout = saved_dropout

    def _update(self, buffer: RolloutBuffer) -> dict[str, float]:
        p = self.cfg.ppo
        t_n = buffer.t * buffer.n
        adv = buffer.advantages.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {
            "obs": buffer.obs.reshape(t_n, -1), "hidden": buffer.hidden.reshape(t_n, -1),
            "is_new": buffer.is_new.reshape(-1), "actions": buffer.actions.reshape(t_n, 3),
            "logp": buffer.logp.reshape(-1), "values": buffer.values.reshape(-1),
            "returns": buffer.returns.reshape(-1), "type_mask": buffer.type_mask.reshape(t_n, 13),
            "src_mask": buffer.src_mask.reshape(t_n, 35), "dst_mask": buffer.dst_mask.reshape(t_n, 49),
            "combat": buffer.combat_label.reshape(-1), "place": buffer.place_label.reshape(-1),
        }
        stats = dict(pg_loss=0.0, v_loss=0.0, entropy=0.0, aux_combat=0.0, aux_place=0.0, clipfrac=0.0,
                     kl_ref=0.0)
        kl_coef = self._kl_coef()
        n_mb = 0
        for _ in range(p.ppo_epochs):
            perm = np.random.permutation(t_n)
            for start in range(0, t_n, p.minibatch_size):
                idx = perm[start:start + p.minibatch_size]
                if len(idx) < 8:
                    continue
                obs = {k: torch.from_numpy(np.ascontiguousarray(v[idx])).to(self.device)
                       for k, v in unflatten_obs(flat["obs"]).items()}
                hidden = torch.from_numpy(flat["hidden"][idx]).to(self.device)
                is_new = torch.from_numpy(flat["is_new"][idx].astype(np.float32)).to(self.device)
                a = torch.from_numpy(flat["actions"][idx]).to(self.device)
                old_logp = torch.from_numpy(flat["logp"][idx]).to(self.device)
                returns = torch.from_numpy(flat["returns"][idx]).to(self.device)
                adv_b = torch.from_numpy(adv[idx]).to(self.device)
                tm = torch.from_numpy(flat["type_mask"][idx]).to(self.device)
                sm = torch.from_numpy(flat["src_mask"][idx]).to(self.device)
                dm = torch.from_numpy(flat["dst_mask"][idx]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._amp):
                    out = self.model.evaluate(
                        obs, hidden, is_new, a[:, 0], a[:, 1], a[:, 2], tm, sm, dm,
                        norm_entropy=p.entropy_normalized, pointer_weight=p.ent_pointer_weight,
                    )
                    logp, entropy, value_logits = out.logp.float(), out.entropy.float(), out.value_logits.float()
                    ratio = torch.exp(logp - old_logp)
                    pg = -torch.min(ratio * adv_b, torch.clamp(ratio, 1 - p.clip_coef, 1 + p.clip_coef) * adv_b).mean()
                    v_loss = F.cross_entropy(value_logits, two_hot_encode(returns, self.cfg.model))
                    ent = entropy.mean()
                    loss = pg + p.vf_coef * v_loss - self._ent_coef() * ent
                    combat = torch.from_numpy(flat["combat"][idx]).to(self.device)
                    c_mask = combat >= 0
                    if c_mask.any():
                        aux_c = F.binary_cross_entropy_with_logits(
                            out.aux_combat.float()[c_mask], combat[c_mask].float())
                        loss = loss + p.aux_combat_coef * aux_c
                    else:
                        aux_c = torch.zeros((), device=self.device)
                    place = torch.from_numpy(flat["place"][idx]).to(self.device)
                    p_mask = place >= 0
                    if p_mask.any():
                        aux_p = F.cross_entropy(out.aux_place.float()[p_mask], place[p_mask])
                        loss = loss + p.aux_place_coef * aux_p
                    else:
                        aux_p = torch.zeros((), device=self.device)
                    if self.ref_model is not None:
                        with torch.no_grad():
                            ref = self.ref_model.evaluate(obs, hidden, is_new, a[:, 0], a[:, 1], a[:, 2], tm, sm, dm)
                        kl = policy_kl(_float_heads(out), _float_heads(ref)).mean()
                        if kl_coef > 0.0:
                            loss = loss + kl_coef * kl
                    else:
                        kl = torch.zeros((), device=self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # The critic / backbone gradient is much larger than the policy-head gradient;
                # a single global-norm clip would let it consume the whole budget, so the
                # policy heads and the rest are clipped separately (each at max_grad_norm).
                torch.nn.utils.clip_grad_norm_(self._policy_params, p.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self._other_params, p.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    clipfrac = ((ratio - 1.0).abs() > p.clip_coef).float().mean()
                for k, v in (("pg_loss", pg), ("v_loss", v_loss), ("entropy", ent), ("aux_combat", aux_c),
                             ("aux_place", aux_p), ("clipfrac", clipfrac), ("kl_ref", kl)):
                    stats[k] += float(v.detach())
                n_mb += 1
        return {k: v / max(n_mb, 1) for k, v in stats.items()}

    # -- main loop --------------------------------------------------------------------------------
    def train(self, total_updates: Optional[int] = None, on_update: Any = None) -> None:
        p = self.cfg.ppo
        total_updates = total_updates or p.total_updates
        ckpt_dir = Path(p.checkpoint_dir)
        buffer = RolloutBuffer(p.rollout_steps, self.pool.n_envs, OBS_DIM, self.cfg.model.d_model)
        while self.update_idx < total_updates:
            lr = self._set_lr()
            placements, returns, sps, league_counts = self.collect(buffer)
            losses = self.update(buffer)
            self.update_idx += 1
            self.total_steps += buffer.t * buffer.n
            self._update_curriculum(placements, league_counts)
            stats = UpdateStats(
                update=self.update_idx, step=self.total_steps,
                mean_reward=float(returns.mean()) if len(returns) else float("nan"),
                avg_placement=float(placements.mean()) if len(placements) else float("nan"),
                top4_rate=float((placements <= 4).mean()) if len(placements) else float("nan"),
                episodes=len(placements), lr=lr, ent_coef=self._ent_coef(), sps=sps, bot_idle=self.bot_idle,
                **losses,
            )
            if self.cfg.env.league_fraction > 0 and self.update_idx % max(p.eval_every, 1) == 0:
                self.refresh_league()      # opponents track the current policy (self-play curriculum)
            if p.eval_every > 0 and (self.update_idx % p.eval_every == 0 or self.update_idx == total_updates):
                result = self.evaluate(p.eval_games)
                stats.eval_placement, stats.eval_top4, stats.eval_win = (
                    result.avg_placement, result.top4_rate, result.win_rate)
                if p.eval_mode == "both":
                    stats.eval_greedy_placement = self.evaluate(p.eval_games, greedy=True).avg_placement
                if result.avg_placement < self.best_placement:
                    self.best_placement = result.avg_placement
                    self.save(ckpt_dir, "best.pt")
            if p.checkpoint_every > 0 and self.update_idx % p.checkpoint_every == 0:
                self.save(ckpt_dir, "latest.pt")
            append_csv(p.log_csv, stats.as_row())
            self.log(
                f"update {stats.update}/{total_updates} steps={stats.step} ret={stats.mean_reward:.2f} "
                f"place={stats.avg_placement:.2f} top4={stats.top4_rate:.0%} ep={stats.episodes} "
                f"pg={stats.pg_loss:.4f} v={stats.v_loss:.3f} ent={stats.entropy:.3f} kl_ref={stats.kl_ref:.3f} "
                f"aux=({stats.aux_combat:.3f},{stats.aux_place:.3f}) clip={stats.clipfrac:.2f} "
                f"eval_place={stats.eval_placement:.2f} ({self._selection_mode()}) idle={stats.bot_idle:.2f} "
                f"lr={stats.lr:.2e} sps={stats.sps:.0f}"
            )
            if on_update is not None:
                on_update(stats)
        self.save(ckpt_dir, "latest.pt")

    def _selection_mode(self) -> str:
        """Play mode of the benchmark that selects best.pt."""
        return "greedy" if self.cfg.ppo.eval_mode == "greedy" else "sampled"

    def evaluate(self, n_games: Optional[int] = None, greedy: Optional[bool] = None) -> EvalResult:
        """Benchmark against full-strength bots; by default in the best.pt selection mode."""
        if greedy is None:
            greedy = self._selection_mode() == "greedy"
        return evaluate_agent(
            self.model, self.cfg, self.patch_path, self.surrogate_path, n_games or self.cfg.ppo.eval_games,
            self.device, deterministic=greedy,
        )

    def league_policy(self) -> LeagueSeatPolicy:
        """CPU copy of the current policy, usable as an opponent snapshot."""
        cpu_model = TFTNetV2(self.cfg.model)
        cpu_model.load_state_dict({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
        return LeagueSeatPolicy(cpu_model)

    def league_state(self) -> dict:
        return self.league_policy().to_state()

    def refresh_league(self) -> None:
        if self.cfg.env.league_fraction > 0:
            self.pool.set_league(self.league_state())

    def close(self) -> None:
        self.pool.close()
