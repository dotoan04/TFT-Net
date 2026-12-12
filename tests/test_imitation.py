"""Behavior cloning: demonstrations, hidden-state replay, cloning loss and the PPO KL term."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tft_rl.cli.train_ppo import build_trainer
from tft_rl.config import load_config
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.data_pipeline.feature_extractor import unflatten_obs
from tft_rl.models.tft_net import TFTNetV2, policy_kl
from tft_rl.training.imitation import BCTrainer, Demos, collect_demos, mc_returns, recompute_hidden


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bc")
    patch_path = build_synthetic_patch_data().save(tmp / "patch_set99.json")
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": str(patch_path), "env.n_envs": 1, "env.seed": 3,
        "ppo.checkpoint_every": "0", "ppo.eval_every": "0", "ppo.cuda_graph": "false",
        "ppo.checkpoint_dir": str(tmp / "ppo"), "ppo.log_csv": str(tmp / "log.csv"),
    })
    trainer = build_trainer(cfg, torch.device("cpu"))
    demos = collect_demos(cfg, str(patch_path), None, ["fast8", "tempo"], n_games=2, n_workers=1, seed=11)
    yield cfg, trainer, demos, tmp
    trainer.close()


def test_demos_are_consistent_and_round_trip(setup) -> None:
    _cfg, _trainer, d, tmp = setup
    assert d.n_episodes == 2 and len(d) > 50
    for e in np.unique(d.episode):
        steps = np.flatnonzero(d.episode == e)
        assert d.is_new[steps[0]]                                   # episodes start a round
        assert len(np.unique(d.place[steps])) == 1 and 0 <= d.place[steps[0]] <= 7
    rows = np.arange(len(d))
    assert d.type_mask[rows, d.actions[:, 0]].all()                 # every action was legal
    assert set(d.bot.tolist()) == {0, 1}
    loaded = Demos.load(d.save(tmp / "demos.npz"))
    assert len(loaded) == len(d) and loaded.bot_names == ("fast8", "tempo")
    assert np.array_equal(loaded.actions, d.actions) and np.array_equal(loaded.obs, d.obs)
    tr, va = d.split(0.5, seed=0)
    assert len(tr) + len(va) == len(d)
    assert not set(np.unique(tr.episode)) & set(np.unique(va.episode))


def test_mc_returns_respect_episode_boundaries(setup) -> None:
    cfg, _trainer, d, _tmp = setup
    ret = mc_returns(d, 1.0, 1.0)
    for e in np.unique(d.episode):
        steps = np.flatnonzero(d.episode == e)
        assert ret[steps[0]] == pytest.approx(float(d.rewards[steps].sum()), rel=1e-4, abs=1e-4)
        assert ret[steps[-1]] == pytest.approx(float(d.rewards[steps[-1]]))


def test_recompute_hidden_matches_a_sequential_rollout(setup) -> None:
    cfg, _trainer, d, _tmp = setup
    torch.manual_seed(0)
    model = TFTNetV2(cfg.model).eval()
    fast = recompute_hidden(model, d, torch.device("cpu"), batch=64)
    slow = np.zeros_like(fast)
    h = torch.zeros(1, cfg.model.d_model)
    with torch.no_grad():
        for t in range(len(d)):
            if t > 0 and d.episode[t] != d.episode[t - 1]:
                h = torch.zeros_like(h)
            slow[t] = h[0].numpy()
            obs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in
                   unflatten_obs(d.obs[t:t + 1].astype(np.float32)).items()}
            _feat, h, _seq = model.backbone(obs, h, torch.tensor([float(d.is_new[t])]))
    np.testing.assert_allclose(fast, slow, atol=1e-4)


def test_cloning_lowers_the_nll(setup) -> None:
    cfg, trainer, d, _tmp = setup
    torch.manual_seed(0)
    model = TFTNetV2(cfg.model)
    bc = BCTrainer(model, cfg, torch.device("cpu"), lr=1e-3, batch_size=128, log_fn=lambda _m: None)
    before = bc.validate(d, mc_returns(d, 1.0, 0.99))["nll"]
    hist = bc.train(d, d, epochs=3)
    assert hist[-1].val_nll < before
    assert model.unit_encoder.id_token_dropout == cfg.model.id_token_dropout   # restored


def test_policy_kl_is_zero_for_identical_policies_and_positive_otherwise(setup) -> None:
    cfg, _trainer, d, _tmp = setup
    torch.manual_seed(0)
    p, q = TFTNetV2(cfg.model).eval(), TFTNetV2(cfg.model).eval()
    idx = np.arange(min(64, len(d)))
    obs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in
           unflatten_obs(d.obs[idx].astype(np.float32)).items()}
    a = torch.from_numpy(d.actions[idx])
    args = (obs, torch.zeros(len(idx), cfg.model.d_model), torch.from_numpy(d.is_new[idx].astype(np.float32)),
            a[:, 0], a[:, 1], a[:, 2], torch.from_numpy(d.type_mask[idx]),
            torch.from_numpy(d.src_mask[idx]), torch.from_numpy(d.dst_mask[idx]))
    with torch.no_grad():
        out_p, out_p2, out_q = p.evaluate(*args), p.evaluate(*args), q.evaluate(*args)
    assert torch.allclose(policy_kl(out_p, out_p2), torch.zeros(len(idx)), atol=1e-5)
    kl = policy_kl(out_p, out_q)
    assert torch.isfinite(kl).all() and (kl >= -1e-5).all() and kl.mean() > 0


def test_ppo_runs_with_a_kl_reference(setup, tmp_path) -> None:
    cfg, trainer, _d, _tmp = setup
    ref_path = trainer.save(tmp_path, "ref.pt")
    cfg2 = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": cfg.data.patch_file, "env.n_envs": 1, "env.seed": 4,
        "ppo.checkpoint_every": "0", "ppo.eval_every": "0", "ppo.cuda_graph": "false",
        "ppo.checkpoint_dir": str(tmp_path / "ppo"), "ppo.log_csv": str(tmp_path / "log.csv"),
        "ppo.kl_ref": str(ref_path), "ppo.kl_coef_start": "0.5", "ppo.kl_coef_end": "0.1",
    })
    t2 = build_trainer(cfg2, torch.device("cpu"))
    try:
        t2.init_weights(ref_path)
        for a, b in zip(t2.model.parameters(), trainer.model.parameters()):
            assert torch.equal(a, b)
        t2.train(1)
        header = (tmp_path / "log.csv").read_text(encoding="utf-8").splitlines()
        row = dict(zip(header[0].split(","), header[1].split(",")))
        kl = float(row["kl_ref"])
        assert np.isfinite(kl) and kl >= 0.0          # starts at the reference: small KL
        assert not any(p.requires_grad for p in t2.ref_model.parameters())
    finally:
        t2.close()
