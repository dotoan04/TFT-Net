"""Typed configuration schema loaded from YAML (Pydantic v2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelConfig(_Base):
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.1
    id_token_dropout: float = 0.4
    d_unit_cont: int = 32
    d_portal: int = 11
    d_aug: int = 16
    d_global: int = 12
    d_opp: int = 12
    d_shop_extra: int = 4
    max_owned_units: int = 20
    max_board_units: int = 12
    max_item_bench: int = 10
    n_shop: int = 5
    n_opponents: int = 7
    n_augments: int = 3
    num_hexes: int = 28
    num_units_vocab: int = 64
    num_items_vocab: int = 32
    value_bins: int = 51
    value_min: float = -6.0
    value_max: float = 6.0
    use_sys2: bool = False


class SurrogateConfig(_Base):
    n_models: int = Field(default=3, ge=1, le=5)
    lambda_unc: float = 1.0
    max_units: int = Field(default=12, description="Board tokens fed to the combat encoder")
    batch_size: int = 64
    stage1_steps: int = 300
    stage2_steps: int = 150
    lr: float = 3e-4
    encoder_lr_scale: float = 0.1
    weight_decay: float = 1e-4
    amp: bool = True
    anchor_mix: float = 0.2
    n_anchor_lobbies: int = 2000
    top_k_weights: list[float] = Field(
        default_factory=lambda: [1.5, 1.3, 1.2, 1.1, 1.0, 0.8, 0.6]
    )
    checkpoint: str = "data/checkpoints/surrogate.pt"


class EnvConfig(_Base):
    n_players: int = Field(default=8, ge=2, le=8)
    max_actions_per_prep: int = 20
    n_envs: int = Field(default=8, ge=1)
    league_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    bots: list[str] = Field(default_factory=lambda: ["hyper_roll", "tempo", "fast8"])
    reward_scale: float = 0.2
    w_combat_win: float = 1.0
    w_hp_loss: float = 0.05
    bot_idle_prob: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="probability that a heuristic bot skips a prep round (curriculum difficulty knob)",
    )
    # Weights of the potential-based dense shaping phi(s) (see MicroTFTEnv._potential):
    w_field_units: float = 0.3   # copy-equivalents on the board / level
    w_star_up: float = 0.5       # extra value of merged units on the board / level
    w_item_equip: float = 0.3    # items on board units / (3 x level)
    w_level: float = Field(default=0.3, ge=0.0, description="level - 1, divided by 9 with the other terms")
    w_interest: float = 0.05     # interest tier / 5 (kept small: gold is not board strength)
    w_pairs: float = Field(
        default=0.0, ge=0.0,
        description="pairs held (two copies of one champion and star, board or bench) / 9",
    )
    w_strength: float = Field(
        default=0.0, ge=0.0,
        description="surrogate solo score of the board: 0 = empty board, 1 = nine 2-star units "
                    "(needs a surrogate; 0 disables)",
    )
    w_uncertainty: float = 0.5
    seed: int = 0


class PPOConfig(_Base):
    total_updates: int = 1000
    rollout_steps: int = 128
    minibatch_size: int = 1024
    ppo_epochs: int = 4
    lr: float = 2.5e-4
    lr_end: float = 2.5e-5
    gamma_inter: float = 0.99
    gamma_intra: float = 1.0
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.03
    ent_coef_end: float = 0.005
    # The exploration bonus of an autoregressive head is its entropy divided by the log of the
    # number of valid options, so an action type is not rewarded for having more sub-choices.
    entropy_normalized: bool = True
    ent_pointer_weight: float = Field(default=0.25, ge=0.0)
    # Reverse curriculum: heuristic bots skip prep rounds with probability ``bot_idle``; the
    # share is lowered when the learner wins its lobbies and raised again when it loses.
    curriculum: bool = False
    curriculum_start: float = Field(default=1.0, ge=0.0, le=1.0)
    curriculum_end: float = Field(default=0.0, ge=0.0, le=1.0)
    curriculum_step: float = Field(default=0.1, gt=0.0, le=1.0)
    curriculum_back: float = Field(default=0.05, ge=0.0, le=1.0)
    curriculum_promote: float = Field(default=2.5, description="lower idle when adjusted placement <= this")
    curriculum_demote: float = Field(default=4.5, description="raise idle when adjusted placement >= this")
    curriculum_window: int = Field(default=30, ge=1, description="finished episodes averaged")
    curriculum_min_episodes: int = Field(default=12, ge=1)
    curriculum_check_every: int = Field(default=5, ge=1)
    curriculum_patience: int = Field(default=20, ge=0, description="updates between two difficulty changes")
    aux_combat_coef: float = 0.1
    aux_place_coef: float = 0.1
    # KL(pi || pi_ref) penalty towards a frozen reference policy (e.g. the behavior-cloned
    # warm start), annealed linearly from kl_coef_start to kl_coef_end over training
    kl_ref: Optional[str] = Field(default=None, description="checkpoint of the reference policy")
    kl_coef_start: float = Field(default=0.0, ge=0.0)
    kl_coef_end: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = 0.5
    amp: bool = True
    cuda_graph: bool = Field(default=True, description="capture the rollout backbone in a CUDA graph")
    eval_every: int = 20
    eval_games: int = 8
    # How the periodic benchmark picks actions.  "sampled" plays the policy that is actually
    # trained; "greedy" (argmax per head) can collapse onto one action type and hide progress.
    # "both" logs the greedy score too.  best.pt is always selected on the sampled score
    # unless eval_mode is "greedy".
    eval_mode: Literal["sampled", "greedy", "both"] = "sampled"
    checkpoint_every: int = 20
    checkpoint_dir: str = "data/checkpoints/ppo"
    log_csv: str = "data/checkpoints/ppo/train_log.csv"


class CrawlConfig(_Base):
    rate_per_second: int = 18
    rate_per_two_minutes: int = 95
    matches_per_player: int = 20
    max_matches: int = 2000
    tiers: list[str] = Field(default_factory=lambda: ["challenger", "grandmaster", "master"])
    game_version: Optional[str] = None
    db_path: str = "data/raw/riot_matches.sqlite"
    jsonl_path: str = "data/raw/riot_matches.jsonl"


class DataConfig(_Base):
    set_number: Optional[int] = None
    raw_cdragon: str = "data/raw/cdragon_latest.json"
    processed_dir: str = "data/processed"
    patch_file: Optional[str] = None
    surrogate_file: Optional[str] = None


class Config(_Base):
    run_name: str = "tft-net-v2"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 42
    model: ModelConfig = Field(default_factory=ModelConfig)
    surrogate: SurrogateConfig = Field(default_factory=SurrogateConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    crawl: CrawlConfig = Field(default_factory=CrawlConfig)
    data: DataConfig = Field(default_factory=DataConfig)

    @field_validator("model")
    @classmethod
    def _check_schema(cls, v: ModelConfig) -> ModelConfig:
        if v.d_model % v.n_heads != 0:
            raise ValueError("model.d_model must be divisible by model.n_heads")
        if v.d_model % 2 != 0:
            raise ValueError("model.d_model must be even")
        return v

    # -- helpers -------------------------------------------------------------------
    def vocab_sizes(self, num_units: int, num_items: int) -> None:
        """Size the ID embedding tables from the loaded patch (0 is padding)."""
        self.model.num_units_vocab = num_units
        self.model.num_items_vocab = num_items

    def resolve_patch_path(self) -> Path:
        """Explicit ``data.patch_file`` if set, else the newest ``patch_set*.json``."""
        if self.data.patch_file:
            return Path(self.data.patch_file)
        candidates = sorted(
            Path(self.data.processed_dir).glob("patch_set*.json"),
            key=lambda p: int(p.stem.removeprefix("patch_set")),
        )
        if not candidates:
            raise FileNotFoundError(
                f"No patch_set*.json in {self.data.processed_dir}; run scripts/fetch_cdragon.py first"
            )
        return candidates[-1]

    @property
    def surrogate_path(self) -> Path:
        if self.data.surrogate_file:
            return Path(self.data.surrogate_file)
        return Path(self.surrogate.checkpoint)


def load_config(path: str | Path, overrides: Optional[dict[str, Any]] = None) -> Config:
    """Load a YAML file (missing keys fall back to defaults) and apply dotted overrides."""
    raw: dict[str, Any] = {}
    p = Path(path)
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(raw)
    for key, value in (overrides or {}).items():
        parts = key.split(".")
        obj: Any = cfg
        for part in parts[:-1]:
            obj = getattr(obj, part)
        current = getattr(obj, parts[-1])
        if isinstance(current, bool):
            value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")
        elif isinstance(current, int) and not isinstance(current, bool):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        setattr(obj, parts[-1], value)
    return cfg
