"""Reporting and chunking options shared by training and inference."""

from typing import Any

import equinox as eqx
import rich.progress as rp
import wandb

from .telemetry import Telemetries


class ExecutionPacket(eqx.Module):
    """Per-run options for telemetry, progress, profiling, and compiled chunk size."""

    progress_manager: rp.Progress | None = None
    run_label: str | None = None
    telemetries: Telemetries = eqx.field(default_factory=Telemetries)
    wandb_settings: wandb.Settings | None = None
    wandb_config: dict[str, Any] | None = None
    enable_profiling: bool = False
    scan_chunk_size: int = 64
