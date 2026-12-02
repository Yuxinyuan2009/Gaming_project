"""Four-bot batch battles and their configuration."""

from .config import BattleConfig, KIT_PRESET, ROLE_PRESET
from .job import BattleJob
from .reference import simulate_battle

__all__ = ["BattleConfig", "BattleJob", "KIT_PRESET", "ROLE_PRESET", "simulate_battle"]
