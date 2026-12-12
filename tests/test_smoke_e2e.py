"""End-to-end smoke run with ``configs/smoke.yaml``.

synthetic patch -> surrogate ensemble (stage 1 anchors + stage 2 on a fake ranked lobby)
-> pretrained TFT-Net v2 -> Dual-Gamma Maskable PPO -> evaluation -> checkpoint save / resume.
The whole test finishes in well under two minutes on CPU.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tft_rl.cli._common import pick_device
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.cli.train_surrogate import run as train_surrogate
from tft_rl.config import load_config
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.data_pipeline.riot_crawler import MatchStore

ROOT = Path(__file__).resolve().parents[1]


def _fake_ranked_match(idx: int, patch) -> dict:
    rng = random.Random(idx)
    placements = rng.sample(range(1, 9), 8)
    items = [it.api_name for it in patch.items]
    return {
        "metadata": {"match_id": f"SMOKE_{idx}"},
        "info": {
            "queue_id": 1100, "tft_set_number": patch.set_number, "game_version": "smoke <Releases/99.1>",
            "participants": [
                {
                    "placement": pl, "level": rng.randint(4, 9),
                    "units": [
                        {"character_id": c.api_name, "tier": rng.randint(1, 3),
                         "itemNames": rng.sample(items, rng.randint(0, 3))}
                        for c in rng.sample(patch.champions, rng.randint(3, 9))
                    ],
                    "augments": [a.api_name for a in rng.sample(patch.augments, 3)],
                }
                for pl in placements
            ],
        },
    }


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    work = tmp_path_factory.mktemp("smoke")
    synthetic = build_synthetic_patch_data()
    patch_path = synthetic.save(work / "patch_set99.json")
    store = MatchStore(work / "riot.sqlite")
    try:
        for idx in range(24):
            match = _fake_ranked_match(idx, synthetic)
            store.add_match_id(f"SMOKE_{idx}", "p")
            store.save_match(f"SMOKE_{idx}", match)
        store.commit()
    finally:
        store.close()
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu",
        "data.patch_file": str(patch_path),
        "data.processed_dir": str(work),
        "surrogate.checkpoint": str(work / "surrogate.pt"),
        "crawl.db_path": str(work / "riot.sqlite"),
        "crawl.game_version": None,
        "ppo.checkpoint_dir": str(work / "ppo"),
        "ppo.log_csv": str(work / "ppo" / "train_log.csv"),
    })
    return cfg, work


def test_smoke_end_to_end(smoke) -> None:
    started = time.time()
    cfg, work = smoke
    device = pick_device(cfg.device)

    # 1. surrogate ensemble (stage 1 synthetic anchors + stage 2 real ranked lobbies)
    ensemble = train_surrogate(cfg, device)
    assert ensemble.n_models == 3 and Path(cfg.surrogate.checkpoint).exists()

    # 2. TFT-Net v2 initialized from the surrogate backbone
    trainer = build_trainer(cfg, device)
    payload = torch.load(cfg.surrogate.checkpoint, map_location="cpu", weights_only=False)
    ref = payload["state_dicts"][0]
    for name, tensor in trainer.model.unit_encoder.state_dict().items():
        assert torch.equal(tensor, ref[f"encoder.unit_encoder.{name}"]), name
    assert torch.equal(trainer.model.portal_proj.weight, ref["portal_proj.weight"])
    assert torch.equal(trainer.model.cond_fuse.net[0].weight, ref["cond_fuse.net.0.weight"])
    n_params = sum(p.numel() for p in trainer.model.parameters())
    assert 100_000 < n_params < 3_000_000

    # 3. Dual-Gamma Maskable PPO (subprocess env pool + surrogate combat referee)
    trainer.train(cfg.ppo.total_updates)
    assert trainer.update_idx == cfg.ppo.total_updates
    latest = Path(cfg.ppo.checkpoint_dir) / "latest.pt"
    best = Path(cfg.ppo.checkpoint_dir) / "best.pt"
    assert latest.exists() and best.exists()
    rows = (Path(cfg.ppo.log_csv)).read_text().strip().splitlines()
    assert len(rows) == cfg.ppo.total_updates + 1 and rows[0].startswith("update")

    # 4. evaluation
    result = trainer.evaluate(cfg.ppo.eval_games)
    assert result.games == cfg.ppo.eval_games and 1.0 <= result.avg_placement <= 8.0
    assert 0.0 <= result.top4_rate <= 1.0 and 0.0 <= result.win_rate <= 1.0

    # 5. checkpoint save / load / resume
    state = torch.load(latest, map_location="cpu", weights_only=False)
    assert state["update"] == cfg.ppo.total_updates
    resumed = build_trainer(cfg, device)
    resumed.load(latest)
    for (n1, p1), (n2, p2) in zip(trainer.model.state_dict().items(), resumed.model.state_dict().items()):
        assert n1 == n2 and torch.equal(p1.cpu(), p2.cpu()), n1
    resumed.train(cfg.ppo.total_updates + 1)          # continues from the checkpoint
    assert resumed.update_idx == cfg.ppo.total_updates + 1
    assert torch.load(latest, map_location="cpu", weights_only=False)["update"] == cfg.ppo.total_updates + 1

    elapsed = time.time() - started
    assert elapsed < 120.0, f"smoke run took {elapsed:.1f}s (budget 120s)"
    print(f"\nsmoke end-to-end: {elapsed:.1f}s, {n_params} parameters, eval={result}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph needs a GPU")
def test_cuda_graph_rollout_matches_eager_evaluation(tmp_path) -> None:
    """Actions collected through the CUDA graph must have the same log-probs as the update pass."""
    from tft_rl.data_pipeline.feature_extractor import OBS_DIM, unflatten_obs
    from tft_rl.training.ppo_trainer import RolloutBuffer

    synthetic = build_synthetic_patch_data()
    patch_path = synthetic.save(tmp_path / "patch_set99.json")
    cfg = load_config("configs/smoke.yaml", {
        "device": "cuda", "data.patch_file": str(patch_path),
        "ppo.checkpoint_dir": str(tmp_path / "ppo"), "ppo.log_csv": str(tmp_path / "log.csv"),
        "ppo.rollout_steps": 24, "ppo.cuda_graph": True, "env.n_envs": 3,
        "env.max_actions_per_prep": 12,
    })
    trainer = build_trainer(cfg, torch.device("cuda"))
    assert trainer._graph is not None
    buffer = RolloutBuffer(cfg.ppo.rollout_steps, 3, OBS_DIM, cfg.model.d_model)
    trainer.collect(buffer)
    flat = buffer.t * buffer.n
    obs = {k: torch.from_numpy(np.ascontiguousarray(v)).cuda()
           for k, v in unflatten_obs(buffer.obs.reshape(flat, -1)).items()}
    out = trainer.model.evaluate(
        obs, torch.from_numpy(buffer.hidden.reshape(flat, -1)).cuda(),
        torch.from_numpy(buffer.is_new.reshape(-1).astype(np.float32)).cuda(),
        torch.from_numpy(buffer.actions.reshape(flat, 3)[:, 0]).cuda(),
        torch.from_numpy(buffer.actions.reshape(flat, 3)[:, 1]).cuda(),
        torch.from_numpy(buffer.actions.reshape(flat, 3)[:, 2]).cuda(),
        torch.from_numpy(buffer.type_mask.reshape(flat, 13)).cuda(),
        torch.from_numpy(buffer.src_mask.reshape(flat, 35)).cuda(),
        torch.from_numpy(buffer.dst_mask.reshape(flat, 49)).cuda(),
    )
    diff = np.abs(out.logp.detach().cpu().numpy() - buffer.logp.reshape(-1)).max()
    assert diff < 1e-3, diff
    stats = trainer.update(buffer)
    assert np.isfinite([v for v in stats.values()]).all()
    trainer.close()


def test_cli_scripts_run_offline(tmp_path) -> None:
    """The CLI entry points work from a clean interpreter (no network, no API key)."""
    patch_path = build_synthetic_patch_data().save(tmp_path / "patch_set99.json")
    env_cmd = [sys.executable, str(ROOT / "scripts" / "fetch_cdragon.py"),
               "--offline-synthetic", "--out-dir", str(tmp_path / "offline")]
    out = subprocess.run(env_cmd, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "offline" / "patch_set99.json").exists()

    surrogate = tmp_path / "surr.pt"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_surrogate.py"), "--config", str(ROOT / "configs" / "smoke.yaml"),
         "--device", "cpu", "--out", str(surrogate), "--stage1-steps", "2", "--stage2-steps", "0",
         "--set", f"data.patch_file={patch_path}"],
        capture_output=True, text=True, timeout=240, cwd=str(ROOT),
    )
    assert out.returncode == 0, out.stderr
    assert surrogate.exists()
    payload = torch.load(surrogate, map_location="cpu", weights_only=False)
    assert len(payload["state_dicts"]) == 3 and payload["config"]["n_models"] == 3

    ckpt_dir = tmp_path / "ppo"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--config", str(ROOT / "configs" / "smoke.yaml"),
         "--device", "cpu", "--total-updates", "1", "--no-resume", "--surrogate", str(surrogate),
         "--set", f"data.patch_file={patch_path}", "--set", f"ppo.checkpoint_dir={ckpt_dir}",
         "--set", f"ppo.log_csv={ckpt_dir / 'log.csv'}", "--set", "env.n_envs=1"],
        capture_output=True, text=True, timeout=240, cwd=str(ROOT),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert (ckpt_dir / "latest.pt").exists()

    metrics = tmp_path / "eval.json"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval_agent.py"), "--config", str(ROOT / "configs" / "smoke.yaml"),
         "--device", "cpu", "--games", "1", "--checkpoint", str(ckpt_dir / "latest.pt"),
         "--surrogate", str(surrogate), "--json", str(metrics),
         "--set", f"data.patch_file={patch_path}"],
        capture_output=True, text=True, timeout=240, cwd=str(ROOT),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    stats = json.loads(metrics.read_text())
    assert stats["games"] == 1 and 1 <= stats["avg_placement"] <= 8


def test_league_self_play_seats_act(tmp_path) -> None:
    """League seats are driven by a frozen policy snapshot and produce legal games."""
    from tft_rl.config import ModelConfig
    from tft_rl.models.tft_net import TFTNetV2
    from tft_rl.sim.micro_tft_env import MicroTFTEnv
    from tft_rl.sim.vec_env import LeagueSeatPolicy, SubprocEnvPool, build_env_fns

    synthetic = build_synthetic_patch_data()
    patch_path = synthetic.save(tmp_path / "patch_set99.json")
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": str(patch_path),
        "ppo.checkpoint_dir": str(tmp_path / "ppo"), "ppo.log_csv": str(tmp_path / "log.csv"),
        "ppo.checkpoint_every": "0", "ppo.eval_every": "1", "ppo.eval_games": "1",
        "env.league_fraction": 1.0, "env.n_envs": 2,
    })
    trainer = build_trainer(cfg, torch.device("cpu"))
    assert isinstance(trainer.pool, SubprocEnvPool)
    trainer.refresh_league()              # shipped to every worker as bytes (no fd per tensor)
    trainer.train(2)                      # exercises league play + refresh inside the loop
    assert trainer.update_idx == 2
    trainer.close()
    # 8 workers x a full-size state dict used to fail with "Too many open files"
    real = load_config("configs/default.yaml", {"device": "cpu", "env.n_envs": "8", "env.seed": "1"})
    torch.manual_seed(0)
    big = TFTNetV2(ModelConfig(num_units_vocab=64, num_items_vocab=78))
    pool = SubprocEnvPool(build_env_fns(real, str(patch_path), None, 1))
    pool.reset()
    pool.set_league(LeagueSeatPolicy(big).to_state())
    pool.close()
    # a single lobby with league seats plays to the end without breaking the invariants
    solo = MicroTFTEnv(cfg.env.model_copy(update={"league_fraction": 1.0}), synthetic, None, seed=3,
                       league_policy=trainer.league_policy())
    rng = np.random.default_rng(0)
    done, steps = False, 0
    while not done and steps < 2000:
        m = solo.action_masks(0)
        a_type = int(rng.choice(np.flatnonzero(m.type_mask)))
        srcs = np.flatnonzero(m.src_mask[a_type])
        src = int(rng.choice(srcs)) if srcs.size else 0
        dsts = np.flatnonzero(m.dst_mask[src])
        _, _, done, _ = solo.step((a_type, src, int(rng.choice(dsts)) if dsts.size else 0))
        steps += 1
    assert solo.pool_total() == int(solo._pool_init.sum())
