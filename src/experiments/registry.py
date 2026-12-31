"""List of all experiments and the function that runs them."""

from __future__ import annotations

import time

import pandas as pd

from ..utils import get_logger
from . import alarms, business, features, segments, simulation, training

LOGGER = get_logger(__name__)

MODULES = [training, features, simulation, business, segments, alarms]
EXPERIMENTS = {name: module for module in MODULES for name in module.EXPERIMENTS}


def run_experiments(dataset: pd.DataFrame, only: list[str] | None = None) -> dict[str, float]:
    """Run the named experiments (all by default), then rebuild the summary report. Returns the seconds used."""
    unknown = set(only or []) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"Unknown experiments {sorted(unknown)}. Choose from {list(EXPERIMENTS)}")
    seconds = {}
    for name in only or EXPERIMENTS:
        started = time.time()
        EXPERIMENTS[name].run(name, dataset)
        seconds[name] = round(time.time() - started, 1)
    from .report import write_experiment_report

    write_experiment_report()
    return seconds
