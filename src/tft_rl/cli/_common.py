from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from tft_rl.config import Config, load_config
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.data_pipeline.patch_schema import PatchData


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="config override, e.g. --set ppo.lr=1e-4")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=None)
    return parser


def resolve(args: argparse.Namespace) -> Config:
    overrides: dict[str, object] = {}
    for item in args.overrides:
        key, _, value = item.partition("=")
        overrides[key] = value
    if getattr(args, "device", None):
        overrides["device"] = args.device
    if getattr(args, "seed", None) is not None:
        overrides["seed"] = args.seed
    return load_config(args.config, overrides)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_patch(cfg: Config) -> PatchData:
    """Newest ``patch_set*.json``; a configured-but-missing ``patch_file`` means "synthetic"."""
    if cfg.data.patch_file:
        path = Path(cfg.data.patch_file)
        return PatchData.load(path) if path.exists() else build_synthetic_patch_data()
    return PatchData.load(cfg.resolve_patch_path())


def load_patch_or_synthetic(cfg: Config) -> PatchData:
    try:
        return load_patch(cfg)
    except FileNotFoundError:
        logging.warning("No patch_set*.json found; using the built-in synthetic patch")
        return build_synthetic_patch_data()


def ensure_patch_path(cfg: Config) -> str:
    """Path of the patch JSON; a missing patch is materialized as the synthetic set."""
    if cfg.data.patch_file:
        path = Path(cfg.data.patch_file)
        if path.exists():
            return str(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(build_synthetic_patch_data().save(path))
    return str(cfg.resolve_patch_path())


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
