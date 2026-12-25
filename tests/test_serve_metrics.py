"""Tests for the dependency-free metrics registry behind ``/metrics``."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pytest

from tulip.serve._metrics import BATCH_SIZE_BUCKETS, MetricsRegistry
from tulip.serve.settings import MAX_BATCH_CEILING

if TYPE_CHECKING:
    from collections.abc import Callable


def _samples(registry: MetricsRegistry, prefix: str) -> list[str]:
    return [line for line in registry.render().splitlines() if line.startswith(prefix)]


class TestPredictions:
    def test_labels_start_at_zero_and_abstentions_stay_apart(self) -> None:
        registry = MetricsRegistry(labels=("podhale", "kurpie"))
        registry.observe_predictions(["podhale", None, "podhale"])
        assert _samples(registry, "tulip_predictions_total") == [
            'tulip_predictions_total{label="kurpie"} 0',
            'tulip_predictions_total{label="podhale"} 2',
        ]
        assert _samples(registry, "tulip_abstentions_total") == ["tulip_abstentions_total 1"]

    @pytest.mark.parametrize(
        ("label", "escaped"),
        [("kaszëby", "kaszëby"), ('a"b', 'a\\"b'), ("a\\b", "a\\\\b"), ("a\nb", "a\\nb")],
    )
    def test_label_values_are_escaped(self, label: str, escaped: str) -> None:
        assert _samples(MetricsRegistry(labels=[label]), "tulip_predictions_total") == [
            f'tulip_predictions_total{{label="{escaped}"}} 0'
        ]

    def test_labels_past_the_ceiling_share_one_series(self) -> None:
        registry = MetricsRegistry(labels=("a", "b", "c"), max_series=2)
        registry.observe_predictions(["a", "c", "d", "c"])
        assert _samples(registry, "tulip_predictions_total") == [
            'tulip_predictions_total{label="<capped>"} 3',
            'tulip_predictions_total{label="a"} 1',
            'tulip_predictions_total{label="b"} 0',
        ]


class TestBatchSizes:
    def test_buckets_reach_the_largest_batch_accepted(self) -> None:
        assert BATCH_SIZE_BUCKETS[0] == 1
        assert BATCH_SIZE_BUCKETS[-1] == MAX_BATCH_CEILING

    def test_a_size_on_an_edge_falls_in_that_bucket_and_counts_are_cumulative(self) -> None:
        registry = MetricsRegistry()
        for size in (1, 2, 3, 512, 513):
            registry.observe_batch_size(size)
        cumulative = [1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5]
        edges = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "+Inf"]
        assert _samples(registry, "tulip_batch_size") == [
            *(
                f'tulip_batch_size_bucket{{le="{edge}"}} {count}'
                for edge, count in zip(edges, cumulative, strict=True)
            ),
            "tulip_batch_size_sum 1031",
            "tulip_batch_size_count 5",
        ]


class TestThreadSafety:
    @pytest.mark.parametrize(
        "use",
        [
            pytest.param(
                lambda r: r.observe(method="GET", path="/", status=200, duration_ms=1.0),
                id="observe",
            ),
            pytest.param(lambda r: r.observe_predictions(["a", None]), id="observe_predictions"),
            pytest.param(lambda r: r.observe_batch_size(2), id="observe_batch_size"),
            pytest.param(lambda r: r.render(), id="render"),
        ],
    )
    def test_every_operation_waits_for_the_lock(
        self, use: Callable[[MetricsRegistry], object]
    ) -> None:
        """Checked directly: racing threads lose an update too rarely to rely on."""
        registry = MetricsRegistry(labels=("a",))
        worker = threading.Thread(target=use, args=(registry,), daemon=True)
        with registry._lock:
            worker.start()
            worker.join(timeout=0.3)
            assert worker.is_alive(), "finished while another thread held the lock"
        worker.join(timeout=10)
        assert not worker.is_alive()
