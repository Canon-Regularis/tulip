"""Pydantic schemas for experiment configuration.

Experiments are declared in YAML and validated into these models. Components
(datasets, features, models, explainers) are referenced by their registry
names plus free-form ``params``, which keeps the config schema stable as new
components are added.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tulip.core.types import TaskType
from tulip.labels.taxonomy import LabelLevel


class ComponentConfig(BaseModel):
    """A registry component reference: its canonical name plus constructor params.

    Attributes:
        name: The registered name. It is checked when the component is built.
        params: Keyword arguments for the component; each component has its own.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SplitConfig(BaseModel):
    """Speaker-disjoint train/validation/test split proportions.

    Attributes:
        train: Share of the data to train on, above 0 and below 1. The three shares
            must add up to 1.
        validation: Share for validation, at least 0 and below 1.
        test: Share for testing, above 0 and below 1.
        group_by: The sample field whose values never cross splits. Keep the default,
            or scores are measured on speakers the model has already seen.
        stratify_by: The label level whose mix each split should keep, or ``None`` to
            ignore labels.
        seed: Seed of the split.
    """

    model_config = ConfigDict(extra="forbid")

    train: float = Field(default=0.70, gt=0.0, lt=1.0)
    validation: float = Field(default=0.15, ge=0.0, lt=1.0)
    test: float = Field(default=0.15, gt=0.0, lt=1.0)
    group_by: str = "speaker_id"
    stratify_by: LabelLevel | None = LabelLevel.DIALECT
    seed: int = 42

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> SplitConfig:
        total = self.train + self.validation + self.test
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"split fractions must sum to 1.0, got {total:.4f}")
        return self


class DataConfig(BaseModel):
    """Which corpora to use and how to prepare them.

    Attributes:
        datasets: The corpora, at least one.
        root: The folder that holds one sub-folder per corpus.
        clean: Whether to clean the text first.
        deduplicate: Whether to drop samples whose text repeats or nearly repeats an
            earlier one.
        min_text_chars: Drop a text with fewer characters than this; 0 keeps all.
    """

    model_config = ConfigDict(extra="forbid")

    datasets: list[ComponentConfig] = Field(min_length=1)
    root: Path = Path("data/raw")
    clean: bool = True
    deduplicate: bool = True
    min_text_chars: int = Field(default=20, ge=0)


class TrainingConfig(BaseModel):
    """Knobs shared across trainable models; model-specific ones go in model params.

    Only the models that are fine-tuned read them, such as ``herbert``.

    Attributes:
        batch_size: Samples per training step, at least 1.
        epochs: Passes over the training data, at least 1.
        learning_rate: Step size of the optimiser, above 0.
    """

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=16, ge=1)
    epochs: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0)


class ExperimentConfig(BaseModel):
    """A complete, reproducible experiment declaration.

    Attributes:
        name: Names the experiment and its folder under ``output_dir``.
        seed: Seeds Python, NumPy and PyTorch when the run starts. Models that use
            randomness also take their own ``seed`` in ``model.params``.
        task: The input: ``text`` or ``audio``.
        target: The label level to predict: ``family``, ``dialect``, ``region``,
            ``village`` or ``voivodeship``.
        data: The corpora and how to prepare them.
        features: The feature extractors, joined into one matrix. Empty for a model
            that reads raw text or audio itself.
        model: The model.
        training: Settings of the fine-tuned models.
        split: The train, validation and test shares.
        output_dir: The folder for everything the run writes.
        abstain_threshold: Between 0 and 1. The model gives no label when its top
            probability is below this. ``None`` means it always answers.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    seed: int = 42
    task: TaskType = TaskType.TEXT
    target: LabelLevel = LabelLevel.DIALECT
    data: DataConfig
    features: list[ComponentConfig] = Field(default_factory=list)
    model: ComponentConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    output_dir: Path = Path("artifacts")
    abstain_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
