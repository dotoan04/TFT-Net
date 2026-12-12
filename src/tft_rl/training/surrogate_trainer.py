"""Two-stage curriculum for the ensemble surrogate combat model.

Stage 1 - synthetic anchors (stages 2-5): Plackett-Luce over sampled lobbies + pairwise
          BCE + Smooth-L1 on the survivor count.
Stage 2 - real meta fine-tune: Plackett-Luce on 8-player ranked lobbies from
          ``tft-match-v1`` mixed with ``anchor_mix`` synthetic anchors; the board encoder
          learns ``encoder_lr_scale`` times slower than the rest.
"""

from __future__ import annotations

import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from tft_rl.config import Config
from tft_rl.data_pipeline.dataset import AnchorGenerator, Lobby, lobbies_to_arrays
from tft_rl.data_pipeline.feature_extractor import FeatureExtractor
from tft_rl.data_pipeline.patch_schema import PatchData
from tft_rl.data_pipeline.riot_crawler import MatchStore
from tft_rl.models.surrogate import (
    SurrogateCombatNet,
    SurrogateEnsemble,
    PlackettLuceLoss,
    alive_loss,
    pairwise_bce_loss,
)

log = logging.getLogger(__name__)

BOARD_KEYS = ("unit_cont", "unit_ids", "item_ids", "mask", "portal", "aug_vec", "aug_mask")
DEFAULT_ANCHOR_WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))


def _batch_seed(seed: int, step: int) -> int:
    """Deterministic, non-repeating seed for the anchors of one training step."""
    return (int(seed) * 1_000_003 + int(step) * 7919) % (2**31 - 1)


def _concat_lobbies(lobbies: list[tuple[dict[str, np.ndarray], np.ndarray]]):
    arrays = {k: np.concatenate([lob[0][k] for lob in lobbies]) for k in BOARD_KEYS}
    return arrays, np.stack([lob[1] for lob in lobbies])


def _assemble_batch(arrays, placements, a, bpair, prob, alive) -> dict[str, np.ndarray]:
    """Layout ``[8 lobby boards | pair side A | pair side B]`` -> one encoder call for all."""
    batch = {k: np.concatenate([arrays[k], a[k], bpair[k]]) for k in BOARD_KEYS}
    winner_is_a = prob >= 0.5
    alive_a = np.where(winner_is_a, alive, np.maximum(1.0, a["mask"].sum(-1) * 0.25)).astype(np.float32)
    alive_b = np.where(~winner_is_a, alive, np.maximum(1.0, bpair["mask"].sum(-1) * 0.25)).astype(np.float32)
    batch["placements"] = placements
    batch["pair_prob"] = prob
    batch["pair_alive"] = alive_a
    batch["pair_alive_b"] = alive_b
    return batch


# -- worker functions (module level so that they are picklable) -------------------------------
def _gen_lobbies(patch: PatchData, max_units: int, seed: int, n: int):
    gen = AnchorGenerator(patch, FeatureExtractor(patch), max_units, seed)
    return _concat_lobbies([gen.sample_lobby() for _ in range(n)])


def _gen_pairs(patch: PatchData, max_units: int, seed: int, n: int):
    gen = AnchorGenerator(patch, FeatureExtractor(patch), max_units, seed)
    return gen.sample_pairs(n)


class AnchorPool:
    """Process pool generating synthetic anchors on spare CPU cores."""

    def __init__(self, patch: PatchData, max_units: int, n_workers: int) -> None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self.patch, self.max_units, self.n_workers = patch, max_units, n_workers
        self._ex = ProcessPoolExecutor(n_workers, mp_context=mp.get_context("fork"))
        self._rng = random.Random(1234)

    def _chunks(self, total: int) -> list[int]:
        base, extra = divmod(total, self.n_workers)
        return [base + (1 if i < extra else 0) for i in range(self.n_workers) if base + (1 if i < extra else 0)]

    def lobby_batch(self, batch_size: int, seed: int):
        futs = [self._ex.submit(_gen_lobbies, self.patch, self.max_units, self._rng.randrange(2**31), n)
                for n in self._chunks(batch_size)]
        parts = [f.result() for f in futs]
        arrays = {k: np.concatenate([p[0][k] for p in parts]) for k in BOARD_KEYS}
        return arrays, np.concatenate([p[1] for p in parts])

    def pair_batch(self, n: int, seed: int):
        futs = [self._ex.submit(_gen_pairs, self.patch, self.max_units, self._rng.randrange(2**31), k)
                for k in self._chunks(n)]
        parts = [f.result() for f in futs]
        return (
            {k: np.concatenate([p[0][k] for p in parts]) for k in BOARD_KEYS},
            {k: np.concatenate([p[1][k] for p in parts]) for k in BOARD_KEYS},
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]),
        )

    def close(self) -> None:
        self._ex.shutdown(wait=False, cancel_futures=True)


def load_real_lobbies(cfg: Config, patch: PatchData, db_path: str | Path | None = None,
                      max_lobbies: int = 20000) -> list[Lobby]:
    """Ranked lobbies from the crawler's SQLite store that match the patch set / version."""
    from tft_rl.data_pipeline.dataset import load_lobbies

    path = Path(db_path or cfg.crawl.db_path)
    if not path.exists():
        return []
    store = MatchStore(path)
    try:
        return load_lobbies(store, patch, cfg.surrogate.max_units, cfg.crawl.game_version, max_lobbies)
    finally:
        store.close()


class SurrogateTrainer:
    def __init__(
        self, cfg: Config, patch: PatchData, device: torch.device | str = "cpu",
        lobbies: Optional[list[Lobby]] = None, log_fn: Callable[[str], None] = log.info,
    ) -> None:
        self.cfg = cfg
        self.patch = patch
        self.device = torch.device(device)
        self.log = log_fn
        self.fx = FeatureExtractor(patch, cfg.model)
        self.pl = PlackettLuceLoss(cfg.surrogate.top_k_weights).to(self.device)
        workers = 0 if self.device.type == "cpu" and (os.cpu_count() or 2) <= 2 else DEFAULT_ANCHOR_WORKERS
        self._pool: Optional[AnchorPool] = None
        self._pool = self._make_pool(workers)
        self.lobbies = lobbies or []
        self._real: Optional[tuple[dict[str, np.ndarray], np.ndarray]] = None
        if self.lobbies:
            self._real = lobbies_to_arrays(self.lobbies, patch, self.fx, cfg.surrogate.max_units)

    def _make_pool(self, workers: int) -> Optional["AnchorPool"]:
        if workers <= 1:
            return None
        try:
            return AnchorPool(self.patch, self.cfg.surrogate.max_units, workers)
        except (OSError, RuntimeError) as exc:  # restricted environments: fall back to in-process
            self.log("anchor worker pool unavailable (%s); generating in-process", exc)
            return None

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()

    # -- data --------------------------------------------------------------------------------
    def _generator(self, seed: int) -> AnchorGenerator:
        return AnchorGenerator(self.patch, self.fx, self.cfg.surrogate.max_units, seed)

    def _to(self, arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device) for k, v in arrays.items()}

    def _make_batch(self, seed: int) -> dict[str, np.ndarray]:
        """One training batch (lobby for Plackett-Luce + pair sides for BCE / alive)."""
        scfg = self.cfg.surrogate
        if self._pool is None:
            gen = self._generator(seed)
            arrays, placements = _concat_lobbies([gen.sample_lobby() for _ in range(scfg.batch_size)])
            a, bpair, prob, alive = self._generator(seed + 1).sample_pairs(scfg.batch_size)
        else:
            arrays, placements = self._pool.lobby_batch(scfg.batch_size, seed)
            a, bpair, prob, alive = self._pool.pair_batch(scfg.batch_size, seed + 1)
        return _assemble_batch(arrays, placements, a, bpair, prob, alive)

    def _real_batch(self, rng: np.random.Generator, batch: int) -> dict[str, np.ndarray]:
        assert self._real is not None
        arrays, placements = self._real                      # arrays: [L * 8, ...] flattened boards
        idx = rng.integers(0, len(placements), size=batch)
        board_idx = (idx[:, None] * 8 + np.arange(8)[None]).reshape(-1)
        return {**{k: v[board_idx] for k, v in arrays.items()}, "placements": placements[idx]}

    # -- losses ------------------------------------------------------------------------------
    def _losses(self, model: SurrogateCombatNet, anchor: dict[str, torch.Tensor],
                real: Optional[dict[str, torch.Tensor]], mix_real: bool) -> dict[str, torch.Tensor]:
        b = anchor["placements"].shape[0]
        # encode every board exactly once: the 8-board lobby and both pair sides
        lobby = {k: v for k, v in anchor.items() if k != "placements"}
        seq, g, mask = model.encode(lobby)
        n_lobby = 8 * b
        seq_a, g_a, mask_a = seq[n_lobby:n_lobby + b], g[n_lobby:n_lobby + b], mask[n_lobby:n_lobby + b]
        seq_b, g_b, mask_b = seq[n_lobby + b:], g[n_lobby + b:], mask[n_lobby + b:]
        scores = model.solo_from(g[:n_lobby]).view(b, 8)
        pl_anchor = self.pl(scores, anchor["placements"])
        win_logit = model.pair_logits(g_a, seq_a, mask_a, g_b, seq_b, mask_b)
        count_a = mask_a.sum(-1).to(win_logit.dtype) - 1.0
        count_b = mask_b.sum(-1).to(win_logit.dtype) - 1.0
        m_ab = model._cross(g_a, seq_b, mask_b)
        m_ba = model._cross(g_b, seq_a, mask_a)
        alive_a = 1.0 + (count_a - 1.0).clamp(min=0.0) * torch.sigmoid(model.alive_head(torch.cat([g_a, m_ab], -1)).squeeze(-1))
        alive_b = 1.0 + (count_b - 1.0).clamp(min=0.0) * torch.sigmoid(model.alive_head(torch.cat([g_b, m_ba], -1)).squeeze(-1))
        bce = pairwise_bce_loss(win_logit, anchor["pair_prob"])
        alive = alive_loss(alive_a, anchor["pair_alive"], count_a) + alive_loss(
            alive_b, anchor["pair_alive_b"], count_b
        )
        losses = {"pl_anchor": pl_anchor, "bce": bce, "alive": alive}
        if mix_real and real is not None:
            _, g_real, _ = model.encode({k: v for k, v in real.items() if k != "placements"})
            losses["pl_real"] = self.pl(model.solo_from(g_real).view(real["placements"].shape),
                                        real["placements"])
        return losses

    def train_stage1(self, model: SurrogateCombatNet, seed: int, steps: Optional[int] = None) -> dict[str, float]:
        steps = steps or self.cfg.surrogate.stage1_steps
        opt = torch.optim.AdamW(model.parameters(), lr=self.cfg.surrogate.lr,
                                weight_decay=self.cfg.surrogate.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.cfg.surrogate.lr, total_steps=max(steps, 1), pct_start=0.1
        )
        return self._loop(model, opt, sched, seed, steps, mix_real=False, tag="stage1")

    def train_stage2(self, model: SurrogateCombatNet, seed: int, steps: Optional[int] = None) -> dict[str, float]:
        steps = steps or self.cfg.surrogate.stage2_steps
        scfg = self.cfg.surrogate
        enc_params = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_params}
        other = [p for p in model.parameters() if id(p) not in enc_ids]
        opt = torch.optim.AdamW(
            [{"params": other, "lr": scfg.lr},
             {"params": enc_params, "lr": scfg.lr * scfg.encoder_lr_scale}],
            weight_decay=scfg.weight_decay,
        )
        return self._loop(model, opt, None, seed, steps, mix_real=True, tag="stage2")

    def _loop(self, model, opt, sched, seed, steps, mix_real, tag) -> dict[str, float]:
        scfg = self.cfg.surrogate
        rng = np.random.default_rng(seed)
        use_amp = scfg.amp and self.device.type == "cuda"
        model.train()
        last: dict[str, float] = {}
        t0 = time.time()
        # anchor generation is pure-Python: draw the next batch in a background thread while
        # the GPU is busy with the current step
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            fut = prefetch.submit(self._make_batch, _batch_seed(seed, 0))
            for step in range(1, steps + 1):
                anchor_np = fut.result()
                if step < steps:
                    fut = prefetch.submit(self._make_batch, _batch_seed(seed, step))
                anchor_t = self._to(anchor_np)
                real_t = self._to(self._real_batch(rng, max(1, scfg.batch_size // 2))) if (
                    mix_real and self._real is not None) else None
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    losses = self._losses(model, anchor_t, real_t, mix_real)
                    if mix_real and real_t is not None:
                        loss = losses["pl_real"] + scfg.anchor_mix * (
                            losses["pl_anchor"] + losses["bce"] + losses["alive"])
                    else:
                        loss = losses["pl_anchor"] + losses["bce"] + losses["alive"]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                    last = {k: float(v.detach()) for k, v in losses.items()}
                    last["loss"] = float(loss.detach())
                    self.log(f"[surrogate {tag} s{seed}] step {step}/{steps} "
                             + " ".join(f"{k}={v:.4f}" for k, v in last.items())
                             + f" ({time.time() - t0:.1f}s)")
        model.eval()
        return last

    # -- ensemble ------------------------------------------------------------------------------
    def fit(self, save_path: str | Path | None = None) -> SurrogateEnsemble:
        scfg = self.cfg.surrogate
        models: list[SurrogateCombatNet] = []
        for m in range(scfg.n_models):
            seed = self.cfg.seed + 1000 * m
            torch.manual_seed(seed)
            model = SurrogateCombatNet(self.cfg.model).to(self.device)
            self.train_stage1(model, seed)
            if self._real is not None and len(self.lobbies) >= 16 and scfg.stage2_steps > 0:
                self.train_stage2(model, seed)
            elif scfg.stage2_steps > 0:
                self.log("No real Riot lobbies found - stage 2 skipped (synthetic anchors only)")
            models.append(model.eval())
        ensemble = SurrogateEnsemble(models, scfg.lambda_unc).to(self.device).eval()
        self.close()
        if save_path:
            ensemble.save(save_path, extra={"set_number": self.patch.set_number,
                                            "n_real_lobbies": len(self.lobbies)})
        return ensemble
