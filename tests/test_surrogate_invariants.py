"""Surrogate combat model invariants: antisymmetry, open-fort safety, stat sensitivity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tft_rl.config import Config, ModelConfig, SurrogateConfig
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.data_pipeline.dataset import AnchorGenerator, encode_boards
from tft_rl.data_pipeline.feature_extractor import FeatureExtractor
from tft_rl.models.layers import StatConditionedUnitEncoder
from tft_rl.models.surrogate import (
    PlackettLuceLoss,
    SurrogateCombatNet,
    SurrogateEnsemble,
    pairwise_bce_loss,
)
from tft_rl.training.surrogate_trainer import SurrogateTrainer

MAX_UNITS = 12


def _cfg() -> ModelConfig:
    patch = build_synthetic_patch_data()
    return ModelConfig(d_model=32, n_heads=4, d_ff=64, n_layers=1, dropout=0.0,
                       num_units_vocab=len(patch.champions) + 1, num_items_vocab=len(patch.items) + 1)


@pytest.fixture(scope="module")
def patch():
    return build_synthetic_patch_data()


@pytest.fixture(scope="module")
def boards(patch):
    fx = FeatureExtractor(patch, _cfg())
    gen = AnchorGenerator(patch, fx, MAX_UNITS, seed=3)
    sampled = [gen.sample_board() for _ in range(8)]
    sampled.append(sampled[0].__class__(units=[], augment_ids=[], portal_id=0))  # open fort
    arrays = encode_boards(sampled, patch, fx, MAX_UNITS)
    return {k: torch.from_numpy(v) for k, v in arrays.items()}


def _subset(boards: dict, idx: list[int]) -> dict:
    return {k: v[idx] for k, v in boards.items()}


def _net(cfg: ModelConfig, seed: int = 0) -> SurrogateCombatNet:
    torch.manual_seed(seed)
    return SurrogateCombatNet(cfg)


def test_exact_antisymmetry(boards) -> None:
    net = _net(_cfg()).eval()
    a, b = _subset(boards, [0, 1, 2, 3]), _subset(boards, [4, 5, 6, 7])
    with torch.no_grad():
        ab = net(a, b)["win_logit"]
        ba = net(b, a)["win_logit"]
    assert torch.allclose(ab, -ba, atol=1e-5, rtol=0)
    assert (ab + ba).abs().max().item() < 1e-5
    # a board against itself is a coin flip
    with torch.no_grad():
        assert torch.allclose(net(a, a)["win_logit"], torch.zeros(4), atol=1e-5)


def test_open_fort_forward_and_backward_are_finite(boards) -> None:
    net = _net(_cfg()).train()  # dropout + ID dropout on
    empty = {k: torch.zeros_like(v) for k, v in _subset(boards, [0, 1]).items()}
    empty["mask"] = empty["mask"].bool()
    empty["aug_mask"] = empty["aug_mask"].bool()
    other = _subset(boards, [2, 3])
    out = net(empty, other)
    for key in ("win_logit", "alive_a", "alive_b", "solo_a"):
        assert torch.isfinite(out[key]).all(), key
    assert torch.allclose(out["alive_a"], torch.ones(2))          # clamped to >= 1
    assert (out["alive_b"] <= out["count_b"]).all()
    loss = out["win_logit"].sum() + out["alive_b"].sum() + net.score_board(empty).sum()
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    assert net.encoder.unit_encoder.id_emb.weight.grad is not None


def test_id_dropout_behaviour() -> None:
    enc = StatConditionedUnitEncoder(10, 8, 16, id_token_dropout=0.4)
    cont = torch.randn(3, 5, 32)
    ids = torch.randint(1, 10, (3, 5))
    items = torch.randint(0, 8, (3, 5, 3))
    mask = torch.ones(3, 5, dtype=torch.bool)
    enc.train()
    torch.manual_seed(0)
    a = enc(cont, ids, items, mask)
    b = enc(cont, ids, items, mask)
    assert not torch.allclose(a, b)                                # stochastic token dropout
    enc.eval()
    assert torch.allclose(enc(cont, ids, items, mask), enc(cont, ids, items, mask))
    # zeroing the ID embedding changes nothing when the gate is 0 (stats carry the signal)
    with torch.no_grad():
        enc.id_gate.fill_(0.0)
        base = enc(cont, ids, items, mask)
        ids2 = ids.clone()
        ids2[ids2 > 0] = (ids2[ids2 > 0] % 9) + 1
        assert torch.allclose(base, enc(cont, ids2, items, mask))


def test_plackett_luce_matches_brute_force() -> None:
    torch.manual_seed(1)
    scores = torch.randn(3, 8)
    placements = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [3, 1, 2, 8, 4, 5, 6, 7], [8, 7, 6, 5, 4, 3, 2, 1]])
    w = [1.5, 1.3, 1.2, 1.1, 1.0, 0.8, 0.6]
    loss = PlackettLuceLoss(w)(scores, placements)
    ref = []
    for s, pl in zip(scores, placements):
        order = torch.argsort(pl)
        remaining = list(order.tolist())
        ll = 0.0
        for rank, item in enumerate(order.tolist()[:-1]):
            ll = ll + w[rank] * (s[item] - torch.logsumexp(s[remaining], 0)).item()
            remaining.remove(item)
        ref.append(-ll / sum(w))
    assert loss.item() == pytest.approx(float(np.mean(ref)), abs=1e-5)
    # higher score for the winner lowers the loss
    better = scores.clone()
    better[0, 0] += 2.0
    assert PlackettLuceLoss(w)(better, placements) < loss


def test_ensemble_uncertainty_and_persistence(tmp_path, boards) -> None:
    ens = SurrogateEnsemble([_net(_cfg(), s) for s in range(3)], lambda_unc=1.0).eval()
    a, b = _subset(boards, [0, 1]), _subset(boards, [2, 3])
    with torch.no_grad():
        out = ens.evaluate_safe_matchup(a, b)
    assert torch.allclose(out["mean_prob"] + (1 - out["mean_prob"]), torch.ones(2), atol=1e-6)
    assert ((out["safe_win_prob"] >= 0) & (out["safe_win_prob"] <= 1)).all()
    assert (out["safe_win_prob"] <= out["mean_prob"] + 1e-6).all()   # penalized towards 0.5 side
    assert (out["std_prob"] >= 0).all()
    path = tmp_path / "ens.pt"
    ens.save(path)
    loaded = SurrogateEnsemble.load(path)
    assert loaded.n_models == 3 and loaded.lambda_unc == pytest.approx(1.0)
    with torch.no_grad():
        again = loaded.evaluate_safe_matchup(a, b)
    assert torch.allclose(again["mean_prob"], out["mean_prob"], atol=1e-6)
    single = SurrogateEnsemble([_net(_cfg())])
    with torch.no_grad():
        assert torch.all(single.evaluate_safe_matchup(a, b)["std_prob"] == 0)


def test_pairwise_bce_is_symmetric(boards) -> None:
    net = _net(_cfg()).eval()
    a, b = _subset(boards, [0, 1]), _subset(boards, [2, 3])
    la = pairwise_bce_loss(net(a, b)["win_logit"], torch.ones(2))
    lb = pairwise_bce_loss(net(b, a)["win_logit"], torch.zeros(2))
    assert torch.allclose(la, lb, atol=1e-5)


def test_score_board_is_sensitive_to_stats(patch) -> None:
    """-40% HP and AD must lower the board score even with token-level ID dropout on."""
    cfg = _cfg()
    surrogate_cfg = SurrogateConfig(n_models=2, batch_size=16, stage1_steps=80, stage2_steps=0, lr=3e-3,
                                    lambda_unc=0.0)
    trainer = SurrogateTrainer(Config(model=cfg, surrogate=surrogate_cfg, seed=5), patch, "cpu")
    ensemble = trainer.fit()
    fx = FeatureExtractor(patch, cfg)
    gen = AnchorGenerator(patch, fx, MAX_UNITS, seed=11)
    # held-out lobbies: the ranking head generalizes beyond the training anchors
    with torch.no_grad():
        top1 = []
        for _ in range(10):
            lobby, placements = gen.sample_lobby()
            scores = ensemble.score_boards({k: torch.from_numpy(v) for k, v in lobby.items()})
            top1.append(int(scores.argmax()) == 0)
    assert sum(top1) >= 5, top1                     # chance level is 1/8

    sampled = [gen.sample_board(stage=4) for _ in range(24)]
    full = {k: torch.from_numpy(v) for k, v in encode_boards(sampled, patch, fx, MAX_UNITS).items()}
    weak = {k: v.clone() for k, v in full.items()}
    weak["unit_cont"][:, :, 0] *= 0.6      # hp
    weak["unit_cont"][:, :, 3] *= 0.6      # attack damage
    torch.manual_seed(0)
    for member in ensemble.models:
        member.train()                      # token-level ID dropout ACTIVE in every member
        assert member.encoder.unit_encoder.training and member.encoder.unit_encoder.id_token_dropout > 0
    members = list(ensemble.models) * 6     # 12 stochastic passes per member
    with torch.no_grad():
        s_full = torch.stack([m.solo_score(full) for m in members]).mean(0)
        s_weak = torch.stack([m.solo_score(weak) for m in members]).mean(0)
    assert torch.isfinite(s_full).all() and torch.isfinite(s_weak).all()
    lower = (s_weak < s_full).float().mean().item()
    assert lower >= 0.9, (lower, (s_weak - s_full).tolist())
    assert (s_full - s_weak).mean().item() > 0.05
    # the pairwise probability moves in the same direction
    ensemble.eval()
    with torch.no_grad():
        p_full = ensemble(full, full)["mean_prob"]
        p_weak = ensemble(weak, full)["mean_prob"]
    assert torch.all(p_weak < 0.5) and torch.allclose(p_full, torch.full_like(p_full, 0.5), atol=1e-5)


def test_parameter_budget() -> None:
    cfg = ModelConfig(num_units_vocab=65, num_items_vocab=78)
    n = sum(p.numel() for p in SurrogateCombatNet(cfg).parameters())
    assert 300_000 < n < 3_000_000


def test_two_hot_symlog_value_roundtrip() -> None:
    from tft_rl.models.tft_net import TFTNetV2, symexp, symlog, two_hot_encode

    cfg = ModelConfig(num_units_vocab=8, num_items_vocab=8)
    model = TFTNetV2(cfg)
    x = torch.tensor([-100.0, -3.5, -0.2, 0.0, 0.7, 3.0, 100.0])
    logits = torch.log(two_hot_encode(x, cfg).clamp(min=1e-8))      # logits reproducing the target
    assert torch.allclose(model.value_from_logits(logits), symexp(symlog(x)), atol=2e-3)
    # an untrained head predicts a small value (not the ~e^6 of the right-most atom)
    torch.manual_seed(0)
    out = TFTNetV2(cfg).value_from_logits(torch.randn(256, cfg.value_bins))
    assert out.abs().max() < 10.0
    assert torch.allclose(symexp(symlog(torch.tensor([1234.0, -0.5]))), torch.tensor([1234.0, -0.5]), atol=1e-4)
