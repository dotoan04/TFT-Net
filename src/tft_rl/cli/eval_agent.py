"""Benchmark a TFT-Net v2 checkpoint against the heuristic bots."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from tft_rl.cli._common import base_parser, ensure_patch_path, pick_device, resolve, setup_logging
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.training.evaluator import evaluate_agent


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = base_parser("Evaluate a TFT-Net v2 checkpoint")
    parser.add_argument("--checkpoint", default=None, help="default: <checkpoint_dir>/best.pt, then latest.pt")
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--surrogate", default=None)
    parser.add_argument("--greedy", action="store_true",
                        help="argmax of every head (diagnostic; the default samples like training)")
    parser.add_argument("--stochastic", action="store_true", help="deprecated: sampling is the default")
    parser.add_argument("--json", default=None, help="optional path to write the metrics as JSON")
    args = parser.parse_args(argv)
    cfg = resolve(args)
    device = pick_device(cfg.device)
    ckpt = args.checkpoint
    if ckpt is None:
        for name in ("best.pt", "latest.pt"):
            cand = Path(cfg.ppo.checkpoint_dir) / name
            if cand.exists():
                ckpt = str(cand)
                break
    trainer = build_trainer(cfg, device, args.surrogate, pretrained=ckpt is None)
    if ckpt:
        trainer.load(ckpt)
    result = evaluate_agent(
        trainer.model, cfg, ensure_patch_path(cfg), trainer.surrogate_path, args.games, device,
        deterministic=args.greedy,
    )
    logging.info("Result: %s", result)
    if args.json:
        Path(args.json).write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")
    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
