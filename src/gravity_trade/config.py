"""Read and validate project-wide experiment settings from YAML."""

from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gravity_trade.paths import ROOT

PositiveFloat = Annotated[float, Field(gt=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Fraction = Annotated[float, Field(gt=0, lt=1)]


class StrictSettings(BaseModel):
    """Reject misspelled keys and implicit type conversion at startup."""

    model_config = ConfigDict(extra="forbid", strict=True)


class GLMSettings(StrictSettings):
    """Penalties and spline basis sizes considered by grouped grid search."""

    alpha: Annotated[list[PositiveFloat], Field(min_length=1)]
    l1_ratio: Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=1)]
    n_knots: Annotated[list[Annotated[int, Field(ge=2)]], Field(min_length=1)]


class LightGBMSettings(StrictSettings):
    """Optuna search ranges, early stopping, and the CPU budget."""

    trials: PositiveInt
    pruning_startup_trials: Annotated[int, Field(ge=0)]
    learning_rate: Annotated[list[PositiveFloat], Field(min_length=2, max_length=2)]
    num_leaves: Annotated[
        list[Annotated[int, Field(ge=2)]], Field(min_length=2, max_length=2)
    ]
    min_child_weight: Annotated[list[PositiveFloat], Field(min_length=2, max_length=2)]
    max_estimators: PositiveInt
    stopping_rounds: PositiveInt
    stopping_min_delta: Annotated[float, Field(ge=0)]
    stopping_size: Fraction
    threads: PositiveInt

    @model_validator(mode="after")
    def validate_bounds(self) -> "LightGBMSettings":
        """Check that each search interval is ordered.

        Args:
            None.

        Returns:
            The validated LightGBM settings object.
        """
        for name in (
            "learning_rate",
            "num_leaves",
            "min_child_weight",
        ):
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError(f"{name} bounds must be in increasing order.")
        return self


class DesignSettings(StrictSettings):
    """One alternative tuning design for the optional design check."""

    name: Annotated[str, Field(min_length=1)]
    folds: Annotated[int, Field(ge=2)] | None = None
    tuning_fraction: Annotated[float, Field(gt=0, le=1)] | None = None
    stopping_size: Fraction | None = None
    trials: PositiveInt | None = None


class ExperimentSettings(StrictSettings):
    """Schema for the entire versioned experiment configuration."""

    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    years: Annotated[list[int], Field(min_length=2, max_length=2)]
    test_size: Fraction
    folds: Annotated[int, Field(ge=2)]
    tuning_fraction: Annotated[float, Field(gt=0, le=1)]
    future_start: int
    bootstrap_repeats: PositiveInt
    diagnostic_sample: PositiveInt
    glm: GLMSettings
    lgbm: LightGBMSettings
    # Optional: only the design check reads it, so the main run works without it.
    design_check: list[DesignSettings] = []

    @model_validator(mode="after")
    def validate_years(self) -> "ExperimentSettings":
        """Check the year window and that the future split falls inside it.

        The first modelled year is one after the first extracted year, and the
        future split needs at least one earlier modelled year for training.

        Args:
            None.

        Returns:
            The validated experiment settings object.
        """
        first, last = self.years
        if first + 1 >= last:
            raise ValueError("years must span at least two modelled years.")
        if not first + 2 <= self.future_start <= last:
            raise ValueError(f"future_start must lie between {first + 2} and {last}.")
        return self


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Read YAML and validate the configuration before any data or model work.

    Args:
        path: Experiment YAML file.

    Returns:
        Validated settings as nested Python mappings.
    """
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExperimentSettings.model_validate(settings).model_dump()


CONFIG = load_config()
SEED: int = CONFIG["seed"]
