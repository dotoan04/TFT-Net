"""Behavior cloning from the heuristic bots (warm start for PPO).

    ./py -m tft_rl.cli.train_bc --games 600 --bots fast8 --epochs 6
    ./py -m tft_rl.cli.train_ppo --no-resume --init-from data/checkpoints/bc/bc.pt \\
        --set ppo.kl_ref=data/checkpoints/bc/bc.pt --set ppo.checkpoint_dir=data/checkpoints/ppo_bc ...
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from tft_rl.cli._common import base_parser, pick_device, resolve, setup_logging
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.training.evaluator import append_csv, evaluate_agent
from tft_rl.training.imitation import BCTrainer, Demos, collect_demos


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = base_parser("Behavior cloning of TFT-Net v2 from the heuristic bots")
    parser.add_argument("--demos", default="data/processed/bc_demos.npz",
                        help="demonstration file: loaded if it exists, else collected and saved here")
    parser.add_argument("--recollect", action="store_true", help="collect even if --demos exists")
    parser.add_argument("--games", type=int, default=600, help="episodes to collect")
    parser.add_argument("--bots", default="fast8", help="comma-separated archetypes played in seat 0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--out", default="data/checkpoints/bc")
    parser.add_argument("--eval-games", type=int, default=32, help="0 skips the benchmark")
    parser.add_argument("--surrogate", default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="do not initialize from the surrogate")
    args = parser.parse_args(argv)
    cfg = resolve(args)
    device = pick_device(cfg.device)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # a single in-process env is enough for the trainer; collection uses its own workers
    cfg_small = cfg.model_copy(update={"env": cfg.env.model_copy(update={"n_envs": 1}),
                                       "ppo": cfg.ppo.model_copy(update={"cuda_graph": False})})
    trainer = build_trainer(cfg_small, device, args.surrogate, pretrained=not args.no_pretrained)
    try:
        demos_path = Path(args.demos)
        if demos_path.exists() and not args.recollect:
            demos = Demos.load(demos_path)
            logging.info("Loaded %d steps / %d episodes (%s) from %s", len(demos), demos.n_episodes,
                         ",".join(demos.bot_names), demos_path)
        else:
            t0 = time.time()
            demos = collect_demos(cfg, trainer.patch_path, trainer.surrogate_path,
                                  [b.strip() for b in args.bots.split(",") if b.strip()],
                                  args.games, args.workers, seed=cfg.seed * 1000 + 50_000)
            demos.save(demos_path)
            ep_place = [int(demos.place[demos.episode == e][0]) + 1 for e in np.unique(demos.episode)]
            logging.info("Collected %d steps / %d episodes in %.0fs (bot avg placement %.2f) -> %s",
                         len(demos), demos.n_episodes, time.time() - t0, float(np.mean(ep_place)), demos_path)

        train_set, val_set = demos.split(args.val_fraction, seed=cfg.seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        log_csv = out / "bc_log.csv"
        bc = BCTrainer(trainer.model, cfg, device, lr=args.lr, batch_size=args.batch_size,
                       vf_coef=cfg.ppo.vf_coef)
        best = {"val_nll": float("inf")}

        def on_epoch(st) -> None:  # noqa: ANN001
            append_csv(log_csv, {k: float(v) for k, v in st.__dict__.items()})
            trainer.save(out, "bc_latest.pt")
            score = st.val_nll if np.isfinite(st.val_nll) else st.nll
            if score < best["val_nll"]:
                best["val_nll"] = score
                trainer.save(out, "bc.pt")

        bc.train(train_set, val_set if len(val_set) else None, args.epochs, on_epoch)
        logging.info("Best validation NLL %.3f -> %s", best["val_nll"], out / "bc.pt")

        if args.eval_games > 0:
            trainer.load(out / "bc.pt")
            report = {}
            for mode, greedy in (("sampled", False), ("greedy", True)):
                res = evaluate_agent(trainer.model, cfg, trainer.patch_path, trainer.surrogate_path,
                                     args.eval_games, device, deterministic=greedy)
                logging.info("BC benchmark (%s): %s", mode, res)
                report[mode] = res.as_dict() | {"placements": res.placements}
            (out / "bc.eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({m: {k: r[k] for k in ("avg_placement", "top4_rate", "win_rate")}
                              for m, r in report.items()}, indent=2))
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
