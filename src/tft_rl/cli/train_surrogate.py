"""Train the ensemble surrogate combat model (2-stage curriculum)."""

from __future__ import annotations

import logging

from tft_rl.cli._common import base_parser, load_patch, pick_device, resolve, setup_logging
from tft_rl.config import Config
from tft_rl.training.surrogate_trainer import SurrogateTrainer, load_real_lobbies


def run(cfg: Config, device, out: str | None = None):
    """Train and save the ensemble; returns it (sizes the ID vocab from ``patch``)."""
    patch = load_patch(cfg)
    cfg.vocab_sizes(len(patch.champions) + 1, len(patch.items) + 1)
    lobbies = load_real_lobbies(cfg, patch)
    logging.info("Patch set %s: %d real ranked lobbies available", patch.set_number, len(lobbies))
    trainer = SurrogateTrainer(cfg, patch, device, lobbies=lobbies)
    return trainer.fit(out or cfg.surrogate_path)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = base_parser("Train the ensemble surrogate combat model")
    parser.add_argument("--out", default=None, help="checkpoint path (default: surrogate.checkpoint)")
    parser.add_argument("--stage1-steps", type=int, default=None)
    parser.add_argument("--stage2-steps", type=int, default=None)
    parser.add_argument("--n-models", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = resolve(args)
    for name in ("stage1_steps", "stage2_steps", "n_models"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg.surrogate, name, value)
    ensemble = run(cfg, pick_device(cfg.device), args.out)
    logging.info("Saved ensemble (%d models) to %s", ensemble.n_models, args.out or cfg.surrogate_path)


if __name__ == "__main__":
    main()
