"""Train TFT-Net v2 with Dual-Gamma Maskable PPO (+ optional league self-play)."""

from __future__ import annotations

import logging
from pathlib import Path

from tft_rl.cli._common import (
    base_parser,
    ensure_patch_path,
    load_patch,
    pick_device,
    resolve,
    setup_logging,
)
from tft_rl.config import Config
from tft_rl.training.ppo_trainer import PPOTrainer


def build_trainer(cfg: Config, device, surrogate: str | None = None, pretrained: bool = True) -> PPOTrainer:
    patch = load_patch(cfg)
    cfg.vocab_sizes(len(patch.champions) + 1, len(patch.items) + 1)
    surrogate_path = surrogate if surrogate is not None else (
        str(cfg.surrogate_path) if cfg.surrogate_path.exists() else None
    )
    if surrogate_path is None:
        logging.warning("No surrogate checkpoint at %s: combat uses the analytic fallback", cfg.surrogate_path)
    trainer = PPOTrainer(cfg, patch, surrogate_path, device, patch_path=ensure_patch_path(cfg))
    if pretrained and surrogate_path:
        trainer.load_surrogate_backbone(surrogate_path)
    return trainer


def run(cfg: Config, device, total_updates: int | None = None, resume: bool = True,
        surrogate: str | None = None, pretrained: bool = True, init_from: str | None = None) -> PPOTrainer:
    trainer = build_trainer(cfg, device, surrogate, pretrained=pretrained and init_from is None)
    latest = Path(cfg.ppo.checkpoint_dir) / "latest.pt"
    if resume and latest.exists():
        trainer.load(latest)            # a run in progress wins over --init-from
    else:
        if resume:
            logging.info("No checkpoint at %s; starting a new run", latest)
        if init_from:
            trainer.init_weights(init_from)
    trainer.refresh_league()
    try:
        trainer.train(total_updates)
    finally:
        trainer.close()
    return trainer


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = base_parser("Train TFT-Net v2 with Dual-Gamma Maskable PPO")
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--surrogate", default=None, help="surrogate checkpoint (default: newest)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="do not initialize from the surrogate")
    parser.add_argument("--init-from", default=None,
                        help="start a new run from these weights (e.g. data/checkpoints/bc/bc.pt)")
    args = parser.parse_args(argv)
    cfg = resolve(args)
    run(cfg, pick_device(cfg.device), args.total_updates, resume=not args.no_resume,
        surrogate=args.surrogate, pretrained=not args.no_pretrained, init_from=args.init_from)


if __name__ == "__main__":
    main()
