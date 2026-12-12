"""Command line entry points (also exposed as thin scripts in ``scripts/``)."""

from tft_rl.cli.crawl_riot import main as crawl_riot_main
from tft_rl.cli.eval_agent import main as eval_agent_main
from tft_rl.cli.fetch_cdragon import main as fetch_cdragon_main
from tft_rl.cli.train_bc import main as train_bc_main
from tft_rl.cli.train_ppo import main as train_ppo_main
from tft_rl.cli.train_surrogate import main as train_surrogate_main

__all__ = [
    "crawl_riot_main", "eval_agent_main", "fetch_cdragon_main", "train_bc_main", "train_ppo_main",
    "train_surrogate_main",
]
