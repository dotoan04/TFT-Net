"""Vectorized environment pool: N independent lobbies stepped in parallel worker processes.

Workers run the simulator (and the surrogate ensemble) on the CPU and return flat
observation vectors; the learner batches them into a single GPU forward pass.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Callable, Optional

import numpy as np
import torch

from tft_rl.config import Config, ModelConfig
from tft_rl.data_pipeline.feature_extractor import OBS_DIM
from tft_rl.sim.masking import ActionMasks
from tft_rl.sim.micro_tft_env import MicroTFTEnv

EnvFn = Callable[[], MicroTFTEnv]


def make_env(config: Config, patch_path: str, surrogate_path: Optional[str], seed: int,
             league_state: Optional[dict] = None) -> MicroTFTEnv:
    """Picklable factory executed inside each worker process."""
    import torch as _torch

    from tft_rl.data_pipeline.patch_schema import PatchData
    from tft_rl.models.surrogate import SurrogateEnsemble

    _torch.set_num_threads(1)
    patch = PatchData.load(patch_path)
    ensemble = SurrogateEnsemble.load(surrogate_path) if surrogate_path else None
    env = MicroTFTEnv(config.env, patch, ensemble, seed=seed)
    if league_state is not None:
        env.league_policy = LeagueSeatPolicy.from_state(league_state)
    return env


def _mask_dict(env: MicroTFTEnv) -> dict[str, np.ndarray]:
    m = env.action_masks(0)
    return {"type_mask": m.type_mask, "src_mask": m.src_mask, "dst_mask": m.dst_mask}


def _worker(remote: Any, parent_remote: Any, env_fn: EnvFn) -> None:
    parent_remote.close()
    torch.set_num_threads(1)
    env = env_fn()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs, info = env.reset(seed=data)
                remote.send((obs, _mask_dict(env), info))
            elif cmd == "step":
                obs, reward, done, info = env.step(data)
                if done:
                    info["terminal_placement"] = info.get("placement")
                    obs, reset_info = env.reset()
                    info["is_new_round"] = True
                remote.send((obs, reward, done, _mask_dict(env), info))
            elif cmd == "masks":
                remote.send(_mask_dict(env))
            elif cmd == "set_league":
                env.league_policy = LeagueSeatPolicy.from_state(data) if data is not None else None
                remote.send(True)
            elif cmd == "set_idle":
                env.bot_idle_prob = float(data)
                remote.send(True)
            elif cmd == "close":
                remote.close()
                break
    except (KeyboardInterrupt, EOFError):
        pass


class LeagueSeatPolicy:
    """Frozen TFT-Net snapshot used as an opponent (runs on the worker's CPU)."""

    def __init__(self, model: "torch.nn.Module") -> None:
        self.model = model.eval()

    def to_state(self) -> dict:
        """Snapshot as plain bytes: raw tensors would be shared through one file
        descriptor per tensor per worker and exhaust the worker's fd limit."""
        import io

        buffer = io.BytesIO()
        torch.save({"config": self.model.cfg.model_dump(), "state_dict": self.model.state_dict()}, buffer)
        return {"bytes": buffer.getvalue()}

    @classmethod
    def from_state(cls, state: dict) -> "LeagueSeatPolicy":
        import io

        from tft_rl.models.tft_net import TFTNetV2

        if "bytes" in state:
            state = torch.load(io.BytesIO(state["bytes"]), map_location="cpu", weights_only=False)
        model = TFTNetV2(ModelConfig.model_validate(state["config"]))
        model.load_state_dict(state["state_dict"])
        return cls(model)

    def __call__(self, obs_flat: np.ndarray, masks: dict[str, np.ndarray]) -> tuple[int, int, int]:
        from tft_rl.data_pipeline.feature_extractor import unflatten_obs

        with torch.no_grad():
            obs = {k: torch.from_numpy(np.asarray(v, dtype=np.float32))[None] for k, v in unflatten_obs(obs_flat).items()}
            # TODO: the hidden state is reset at every call, unlike the learner's recurrent rollout
            h = torch.zeros(1, self.model.d)
            tm = torch.from_numpy(masks["type_mask"])[None]
            sm = torch.from_numpy(masks["src_mask"])[None]
            dm = torch.from_numpy(masks["dst_mask"])[None]
            a_t, a_s, a_d, *_ = self.model.act(
                obs, h, torch.ones(1), tm, sm, dm, deterministic=False
            )  # sampled like the learner: greedy play collapses onto MOVE spam
        return int(a_t[0]), int(a_s[0]), int(a_d[0])


class _SyncWorker:
    """In-process stand-in for a worker (tests / debugging)."""

    def __init__(self, env_fn: EnvFn) -> None:
        torch.set_num_threads(1)
        self.env = env_fn()

    def reset(self, seed: Optional[int]) -> tuple:
        obs, info = self.env.reset(seed=seed)
        return obs, _mask_dict(self.env), info

    def step(self, action: tuple[int, int, int]) -> tuple:
        obs, reward, done, info = self.env.step(action)
        if done:
            info["terminal_placement"] = info.get("placement")
            obs, _ = self.env.reset()
            info["is_new_round"] = True
        return obs, reward, done, _mask_dict(self.env), info

    def set_league(self, state: Optional[dict]) -> None:
        self.env.league_policy = LeagueSeatPolicy.from_state(state) if state is not None else None

    def set_idle(self, prob: float) -> None:
        self.env.bot_idle_prob = float(prob)

    def close(self) -> None:
        pass


class EnvPool:
    """Common interface of :class:`SubprocEnvPool` and :class:`SyncEnvPool`."""

    n_envs: int

    def set_league(self, state: Optional[dict]) -> None: ...
    def set_idle(self, prob: float) -> None: ...
    def reset(self, seeds: Optional[list[int]] = None) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict]]: ...
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict]]: ...
    def close(self) -> None: ...


class SubprocEnvPool(EnvPool):
    """N environments in N daemon processes communicating through pipes."""

    def __init__(self, env_fns: list[EnvFn], start_method: str = "fork") -> None:
        self.n_envs = len(env_fns)
        ctx = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in env_fns])
        self.processes = [
            ctx.Process(target=_worker, args=(work, remote, fn), daemon=True)
            for work, remote, fn in zip(work_remotes, self.remotes, env_fns)
        ]
        for p in self.processes:
            p.start()
        for work in work_remotes:
            work.close()
        self.closed = False
        for p in self.processes:  # surface a crashed worker (e.g. a bad patch path) right away
            if not p.is_alive() and p.exitcode not in (0, None):
                self.close()
                raise RuntimeError(f"environment worker died at startup (exit code {p.exitcode})")

    def set_league(self, state: Optional[dict]) -> None:
        for r in self.remotes:
            r.send(("set_league", state))
        for r in self.remotes:
            r.recv()

    def set_idle(self, prob: float) -> None:
        for r in self.remotes:
            r.send(("set_idle", prob))
        for r in self.remotes:
            r.recv()

    def reset(self, seeds: Optional[list[int]] = None):
        seeds = seeds or [None] * self.n_envs  # type: ignore[list-item]
        for r, seed in zip(self.remotes, seeds):
            r.send(("reset", seed))
        results = [r.recv() for r in self.remotes]
        return _stack(results)

    def step(self, actions: np.ndarray):
        for r, a in zip(self.remotes, actions):
            r.send(("step", (int(a[0]), int(a[1]), int(a[2]))))
        results = [r.recv() for r in self.remotes]
        return _stack(results)

    def close(self) -> None:
        if self.closed:
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.closed = True


class SyncEnvPool(EnvPool):
    """Same interface, executed sequentially in the current process."""

    def __init__(self, env_fns: list[EnvFn]) -> None:
        self.workers = [_SyncWorker(fn) for fn in env_fns]
        self.n_envs = len(self.workers)

    def set_league(self, state: Optional[dict]) -> None:
        for w in self.workers:
            w.set_league(state)

    def set_idle(self, prob: float) -> None:
        for w in self.workers:
            w.set_idle(prob)

    def reset(self, seeds: Optional[list[int]] = None):
        seeds = seeds or [None] * self.n_envs  # type: ignore[list-item]
        return _stack([w.reset(s) for w, s in zip(self.workers, seeds)])

    def step(self, actions: np.ndarray):
        return _stack([w.step((int(a[0]), int(a[1]), int(a[2]))) for w, a in zip(self.workers, actions)])

    def close(self) -> None:
        pass


def _stack(results: list[tuple]) -> tuple[np.ndarray, Any, Any, Any, Any]:
    if len(results[0]) == 3:  # reset
        obs = np.stack([r[0] for r in results]).astype(np.float32)
        masks = {k: np.stack([r[1][k] for r in results]) for k in results[0][1]}
        return obs, masks, [r[2] for r in results]
    obs = np.stack([r[0] for r in results]).astype(np.float32)
    rewards = np.asarray([r[1] for r in results], dtype=np.float32)
    dones = np.asarray([r[2] for r in results], dtype=bool)
    masks = {k: np.stack([r[3][k] for r in results]) for k in results[0][3]}
    return obs, rewards, dones, masks, [r[4] for r in results]


def build_env_fns(config: Config, patch_path: str, surrogate_path: Optional[str], base_seed: int,
                  n_envs: Optional[int] = None) -> list[EnvFn]:
    n = n_envs or config.env.n_envs
    return [
        (lambda i=i: make_env(config, patch_path, surrogate_path, base_seed + 1000 * i))
        for i in range(n)
    ]


__all__ = [
    "EnvPool", "SubprocEnvPool", "SyncEnvPool", "LeagueSeatPolicy", "build_env_fns", "make_env",
    "OBS_DIM", "ActionMasks",
]
