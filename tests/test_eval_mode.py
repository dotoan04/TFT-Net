"""Benchmark play mode: sampled by default, best.pt selected on the sampled score."""

from __future__ import annotations

import csv

import pytest
import torch

from tft_rl.cli.train_ppo import build_trainer
from tft_rl.config import load_config
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.training.evaluator import EvalResult, append_csv


def _trainer(tmp_path, **ppo):  # noqa: ANN001
    patch_path = build_synthetic_patch_data().save(tmp_path / "patch_set99.json")
    cfg = load_config("configs/smoke.yaml", {
        "device": "cpu", "data.patch_file": str(patch_path), "env.n_envs": 1, "env.seed": 1,
        "ppo.checkpoint_every": "0", "ppo.checkpoint_dir": str(tmp_path / "ppo"),
        "ppo.log_csv": str(tmp_path / "log.csv"),
        **{f"ppo.{k}": str(v) for k, v in ppo.items()},
    })
    return build_trainer(cfg, torch.device("cpu"))


@pytest.mark.parametrize("mode,greedy_calls", [("sampled", [False]), ("greedy", [True]),
                                               ("both", [False, True])])
def test_eval_mode_selects_play_mode(tmp_path, monkeypatch, mode, greedy_calls) -> None:  # noqa: ANN001
    import tft_rl.training.ppo_trainer as pt

    calls: list[bool] = []

    def fake_eval(model, cfg, patch_path, surrogate_path, n_games, device, deterministic=False):  # noqa: ANN001
        calls.append(deterministic)
        return EvalResult(games=1, avg_placement=3.0 if not deterministic else 8.0)

    monkeypatch.setattr(pt, "evaluate_agent", fake_eval)
    trainer = _trainer(tmp_path, eval_mode=mode, eval_every=1, eval_games=1)
    try:
        trainer.train(1)
    finally:
        trainer.close()
    assert calls == greedy_calls
    rows = list(csv.DictReader(open(tmp_path / "log.csv", encoding="utf-8")))
    assert float(rows[-1]["eval_placement"]) == (8.0 if mode == "greedy" else 3.0)
    if mode == "both":
        assert float(rows[-1]["eval_greedy_placement"]) == 8.0
    assert (tmp_path / "ppo" / "best.pt").exists()


def test_best_placement_reset_when_selection_mode_changes(tmp_path) -> None:
    trainer = _trainer(tmp_path, eval_every=0)
    try:
        trainer.best_placement = 2.0
        trainer.best_eval_mode = "greedy"            # as written by an older greedy-selected run
        path = trainer.save(tmp_path / "ck", "old.pt")
        trainer.best_eval_mode = "sampled"
        trainer.load(path)
        assert trainer.best_placement == 9.0
        trainer.best_placement = 4.0
        path = trainer.save(tmp_path / "ck", "new.pt")
        trainer.load(path)
        assert trainer.best_placement == 4.0          # same mode: kept
    finally:
        trainer.close()


def test_append_csv_rewrites_header_when_columns_change(tmp_path) -> None:
    path = tmp_path / "log.csv"
    append_csv(path, {"a": 1.0, "b": 2.0})
    append_csv(path, {"a": 3.0, "c": 4.0, "b": 5.0})
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [r["a"] for r in rows] == ["1.0", "3.0"]
    assert [r["b"] for r in rows] == ["2.0", "5.0"]
    assert [r["c"] for r in rows] == ["", "4.0"]
