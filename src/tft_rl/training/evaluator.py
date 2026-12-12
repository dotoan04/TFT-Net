"""Evaluator: Avg Placement / Top-4 rate / Win rate of an agent against the heuristic bots."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from tft_rl.config import Config
from tft_rl.data_pipeline.feature_extractor import unflatten_obs
from tft_rl.models.tft_net import TFTNetV2
from tft_rl.sim.vec_env import EnvPool, SyncEnvPool, build_env_fns

# obs [N, D] float32, masks dict, hidden [N, d], is_new [N] -> actions [N, 3] int64, new hidden
ActFn = Callable[[np.ndarray, dict[str, np.ndarray], torch.Tensor, np.ndarray], tuple[np.ndarray, torch.Tensor]]


@dataclass
class EvalResult:
    games: int = 0
    avg_placement: float = 4.5
    top4_rate: float = 0.0
    win_rate: float = 0.0
    mean_return: float = 0.0
    mean_rounds: float = 0.0
    placements: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        return {
            "games": float(self.games), "avg_placement": self.avg_placement,
            "top4_rate": self.top4_rate, "win_rate": self.win_rate,
            "mean_return": self.mean_return, "mean_rounds": self.mean_rounds,
        }

    def __str__(self) -> str:
        return (
            f"games={self.games} avg_placement={self.avg_placement:.3f} "
            f"top4={self.top4_rate:.1%} win={self.win_rate:.1%} return={self.mean_return:.2f} "
            f"rounds={self.mean_rounds:.1f}"
        )


@torch.no_grad()
def model_act_fn(model: TFTNetV2, device: torch.device, deterministic: bool = False,
                 amp: bool = False) -> ActFn:
    def act(obs: np.ndarray, masks: dict[str, np.ndarray], hidden: torch.Tensor,
            is_new: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
        hidden = hidden.to(device)
        obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device)
                 for k, v in unflatten_obs(obs).items()}
        tm = torch.from_numpy(masks["type_mask"]).to(device)
        sm = torch.from_numpy(masks["src_mask"]).to(device)
        dm = torch.from_numpy(masks["dst_mask"]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            a_t, a_s, a_d, _logp, hidden, _value = model.act(
                obs_t, hidden, torch.from_numpy(is_new.astype(np.float32)).to(device), tm, sm, dm,
                deterministic=deterministic,
            )
        actions = np.stack([a_t.cpu().numpy(), a_s.cpu().numpy(), a_d.cpu().numpy()], axis=-1)
        return actions.astype(np.int64), hidden

    return act


def evaluate_policy(act_fn: ActFn, pool: EnvPool, n_games: int, d_model: int,
                    max_steps: int = 200_000) -> EvalResult:
    """Play until ``n_games`` episodes finished; ``act_fn`` controls every seat-0 agent."""
    obs, masks, infos = pool.reset()
    n = pool.n_envs
    hidden = torch.zeros(n, d_model)
    is_new = np.ones(n, dtype=bool)
    returns = np.zeros(n, dtype=np.float64)
    rounds = np.zeros(n, dtype=np.int64)
    finished_returns: list[float] = []
    finished_rounds: list[int] = []
    placements: list[int] = []
    steps = 0
    while len(placements) < n_games and steps < max_steps:
        actions, hidden = act_fn(obs, masks, hidden, is_new)
        obs, rewards, dones, masks, infos = pool.step(actions)
        returns += rewards
        rounds += np.asarray([bool(i.get("is_new_round")) for i in infos])
        hidden = hidden.cpu()
        is_new = np.asarray([bool(i.get("is_new_round")) for i in infos])
        steps += 1
        for i, info in enumerate(infos):
            if dones[i]:
                placements.append(int(info["terminal_placement"]))
                finished_returns.append(float(returns[i]))
                finished_rounds.append(int(rounds[i]))
                returns[i] = 0.0
                rounds[i] = 0
    if not placements:
        return EvalResult()
    pl = np.asarray(placements[:n_games])
    return EvalResult(
        games=len(pl), avg_placement=float(pl.mean()), top4_rate=float((pl <= 4).mean()),
        win_rate=float((pl == 1).mean()), mean_return=float(np.mean(finished_returns[:n_games])),
        mean_rounds=float(np.mean(finished_rounds[:n_games])), placements=pl.tolist(),
    )


def evaluate_agent(
    model: TFTNetV2, config: Config, patch_path: str, surrogate_path: Optional[str], n_games: int,
    device: torch.device | str = "cpu", deterministic: bool = False, seed: int = 987_654,
    league_state: Optional[dict] = None,
) -> EvalResult:
    """Benchmark a checkpoint against the heuristic bots (no league seats).

    Actions are sampled by default: that is the policy PPO trains.  ``deterministic=True``
    (argmax of every head) is a diagnostic only, it can collapse onto one action type.
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()
    # the benchmark is always the full-strength lobby: no league seats, no idle bots
    env_cfg = config.env.model_copy(update={"league_fraction": 0.0, "n_envs": min(n_games, 8), "bot_idle_prob": 0.0})
    eval_cfg = config.model_copy(update={"env": env_cfg})
    fns = build_env_fns(eval_cfg, patch_path, surrogate_path, seed, n_envs=env_cfg.n_envs)
    if league_state is not None:
        from tft_rl.sim.vec_env import LeagueSeatPolicy

        fns = [_with_league(fn, LeagueSeatPolicy.from_state(league_state)) for fn in fns]
    pool = SyncEnvPool(fns)
    try:
        return evaluate_policy(
            model_act_fn(model, device, deterministic, amp=False), pool, n_games, config.model.d_model
        )
    finally:
        pool.close()
        if was_training:
            model.train()


def _with_league(fn, policy):  # type: ignore[no-untyped-def]
    def factory():  # type: ignore[no-untyped-def]
        env = fn()
        env.league_policy = policy
        return env
    return factory


def append_csv(path: str | Path, row: dict[str, float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            old_fields = reader.fieldnames or []
            if old_fields != list(row.keys()):
                # columns changed (e.g. resuming an older run): rewrite with the union of columns
                old_rows = list(reader)
                fields = list(row.keys()) + [f for f in old_fields if f not in row]
                with path.open("w", newline="", encoding="utf-8") as out:
                    writer = csv.DictWriter(out, fieldnames=fields, restval="")
                    writer.writeheader()
                    writer.writerows(old_rows)
                row = {f: row.get(f, "") for f in fields}
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def benchmark_inference(
    model: TFTNetV2, obs_dim: int, device: torch.device | str = "cpu", batch_size: int = 1,
    iters: int = 200,
) -> dict[str, float]:
    """Median latency (ms) of one batched policy step: eager forward vs CUDA graph (if GPU)."""
    from tft_rl.sim.masking import MaskView, ShopView, compute_masks

    device = torch.device(device)
    model = model.to(device).eval()
    rng = np.random.default_rng(0)
    obs = rng.random((batch_size, obs_dim), dtype=np.float32)
    view = MaskView(gold=10, level=5, units=[], bench_free=9, shop=[ShopView(-1, 0)] * 5, item_bench=[-1] * 10)
    m = compute_masks(view)
    masks = {
        "type_mask": np.repeat(m.type_mask[None], batch_size, 0),
        "src_mask": np.repeat(m.src_mask[None], batch_size, 0),
        "dst_mask": np.repeat(m.dst_mask[None], batch_size, 0),
    }
    hidden = torch.zeros(batch_size, model.cfg.d_model, device=device)
    is_new = np.ones(batch_size, dtype=bool)
    act = model_act_fn(model, device, deterministic=True)

    def _time(fn) -> float:  # noqa: ANN001
        for _ in range(20):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(samples))

    result = {"eager_ms": _time(lambda: act(obs, masks, hidden, is_new))}
    if device.type == "cuda":
        from tft_rl.training.ppo_trainer import CudaGraphActor

        actor = CudaGraphActor(model, batch_size, obs_dim, device)
        result["cuda_graph_ms"] = _time(lambda: actor(obs, is_new))
    return result
