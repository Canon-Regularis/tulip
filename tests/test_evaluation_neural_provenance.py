"""Provenance names a neural board's torch stack and its pinned competitors.

A neural row depends on the installed torch build, which the lockfile cannot
describe (a CUDA wheel is not in ``uv.lock``), so a board with a neural
competitor records the installed versions. A classical board must not change at
all, or the committed boards would stop reproducing byte for byte.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tulip.config.schemas import ComponentConfig
from tulip.evaluation._provenance import build_provenance
from tulip.evaluation._provenance_env import neural_dependencies
from tulip.evaluation.efficiency import count_parameters
from tulip.evaluation.leaderboard import LeaderboardSuite

_CONFIG = Path(__file__).resolve().parents[1] / "benchmarks" / "configs" / "char_baseline.yaml"
_PIN = "50e33e0567be0c0b313832314c586e3df0dc2297"


def _suite(*models: str | ComponentConfig) -> LeaderboardSuite:
    return LeaderboardSuite(name="s", configs=[_CONFIG], models=list(models))


class TestCompetitorRecords:
    def test_a_suite_entry_may_carry_params(self) -> None:
        suite = LeaderboardSuite.model_validate(
            {
                "name": "s",
                "configs": [str(_CONFIG)],
                "models": ["majority", {"name": "herbert", "params": {"revision": _PIN}}],
            }
        )
        (_, herbert) = suite.models
        assert isinstance(herbert, ComponentConfig)
        assert herbert.params == {"revision": _PIN}

    def test_provenance_keeps_names_and_records_params(self) -> None:
        suite = _suite(
            ComponentConfig(name="herbert", params={"revision": _PIN}), "majority", "linear_svm"
        )
        models = build_provenance([], suite, split="test")["models"]
        assert models == [
            {"name": "herbert", "params": {"revision": _PIN}},
            "linear_svm",
            "majority",
        ]

    def test_a_classical_board_is_unchanged(self) -> None:
        provenance = build_provenance([], _suite("majority", "logistic_regression"), split="test")
        assert provenance["models"] == ["logistic_regression", "majority"]
        assert "neural_dependencies" not in provenance["environment"]


class TestNeuralDependencies:
    def test_a_neural_competitor_adds_the_torch_stack(self) -> None:
        suite = _suite("majority", ComponentConfig(name="herbert", params={"revision": _PIN}))
        environment = build_provenance([], suite, split="test")["environment"]
        assert set(environment["neural_dependencies"]) == {"torch", "transformers"}

    def test_speech_adds_torchaudio_and_speechbrain(self) -> None:
        assert set(neural_dependencies(["speech"])) == {
            "speechbrain",
            "torch",
            "torchaudio",
            "transformers",
        }

    def test_the_recorded_packages_are_the_extras_own(self) -> None:
        # Kept in step with pyproject.toml, so provenance never names a package
        # the extra does not install, or misses one it does.
        import tomllib
        from packaging.requirements import Requirement

        from tulip.evaluation._provenance_env import NEURAL_EXTRAS

        root = Path(__file__).resolve().parents[1]
        extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
        for extra, packages in NEURAL_EXTRAS.items():
            declared = {Requirement(spec).name.lower() for spec in extras[extra]}
            neural = declared - {"datasets", "accelerate", "sentencepiece"}
            assert set(packages) == neural, extra

    def test_classical_extras_add_nothing(self) -> None:
        assert neural_dependencies([]) == {}
        assert neural_dependencies(["boosting", "fasttext", "anthropic"]) == {}

    def test_packages_are_listed_in_a_stable_order(self) -> None:
        recorded = neural_dependencies(["speech", "transformers"])
        assert list(recorded) == sorted(recorded)


class TestNeuralParameterCount:
    def test_a_wrapper_is_counted_through_its_torch_module(self) -> None:
        tensors = [SimpleNamespace(numel=lambda: 10), SimpleNamespace(numel=lambda: 5)]
        module = SimpleNamespace(parameters=lambda: iter(tensors))
        wrapper = SimpleNamespace(model_=module)
        assert count_parameters(wrapper) == 15

    def test_an_unfitted_wrapper_has_no_count(self) -> None:
        assert count_parameters(SimpleNamespace(model_=None)) is None
