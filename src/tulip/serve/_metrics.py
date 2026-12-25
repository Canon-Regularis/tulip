"""Dependency-free, in-process metrics for the serving app.

The HTTP service must be observable in production, but pulling in
``prometheus_client`` would add a hard dependency to an optional extra whose
only need is a handful of counters. This module implements just enough of the
`Prometheus text exposition format
<https://prometheus.io/docs/instrumenting/exposition_formats/>`_ to be scraped:
a request counter labelled by ``(method, path, status)``, a per-path latency
summary (``_sum`` + ``_count``), and what the model did: predictions per label,
abstentions, and a histogram of batch sizes.

The registry is thread-safe (a single lock guards all mutation and snapshotting)
because a WSGI/ASGI server may service requests on multiple worker threads, and
a torn read of the counter maps would corrupt the exposition output.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

#: Metric names, kept as constants so the recorders and the renderer never drift.
_COUNTER_NAME = "tulip_requests_total"
_DURATION_NAME = "tulip_request_duration_ms"
_PREDICTIONS_NAME = "tulip_predictions_total"
_ABSTENTIONS_NAME = "tulip_abstentions_total"
_BATCH_SIZE_NAME = "tulip_batch_size"

#: Upper edges of the batch-size histogram: powers of two up to
#: :data:`~tulip.serve.settings.MAX_BATCH_CEILING`, the largest batch accepted.
BATCH_SIZE_BUCKETS = tuple(2**power for power in range(10))

#: Exposition ``Content-Type`` for the Prometheus text format (version 0.0.4).
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

#: Label value a new series collapses into once the cardinality ceiling is hit.
_CAPPED = "<capped>"

#: Defense-in-depth ceiling on distinct label tuples per metric. The middleware
#: already labels by bounded route templates, and predictions by the model's own
#: classes, so this is never reached in normal use; it caps memory should a
#: future label source (a new path parameter) ever leak an unbounded value into
#: the registry, turning a would-be OOM into a lost detail.
_DEFAULT_MAX_SERIES = 1024


def _escape_label_value(value: str) -> str:
    """Escape a Prometheus label value (backslash, double-quote, newline).

    Path templates and methods are effectively a closed vocabulary here, but
    escaping is cheap insurance against a future route whose template contains a
    character that would otherwise produce malformed exposition text.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class MetricsRegistry:
    """Thread-safe tally of requests, latency, and what the model predicted.

    One instance is created per :func:`~tulip.serve.app.create_app` call and
    closed over by the observability middleware, the predict endpoints and the
    ``/metrics`` endpoint, so metrics are naturally scoped to a single
    application rather than leaking across apps (which matters for isolated tests).

    Args:
        labels: Every label the model can predict. Each is reported as 0 until it
            is first predicted, so a label that never comes up is visible.
        max_series: Ceiling on distinct label tuples per metric. Labels past it
            are not listed, and their predictions count under ``<capped>``.
    """

    def __init__(
        self, *, labels: Sequence[str] = (), max_series: int = _DEFAULT_MAX_SERIES
    ) -> None:
        self._lock = threading.Lock()
        self._max_series = max_series
        self._request_counts: dict[tuple[str, str, int], int] = {}
        self._duration_sum_ms: dict[str, float] = {}
        self._duration_count: dict[str, int] = {}
        self._predictions = dict.fromkeys(labels[:max_series], 0)
        self._abstentions = 0
        # One tally per bucket, plus a last one for anything above the top edge.
        self._batch_buckets = [0] * (len(BATCH_SIZE_BUCKETS) + 1)
        self._batch_size_sum = 0

    def observe(self, *, method: str, path: str, status: int, duration_ms: float) -> None:
        """Record one completed request.

        Args:
            method: HTTP method (``GET``, ``POST``, ...), normalised by the caller
                to a bounded set so an arbitrary extension method cannot explode
                cardinality.
            path: The matched route *template* (e.g. ``/predict/text``), never the
                concrete URL, so path parameters cannot explode cardinality.
            status: Final HTTP status code of the response.
            duration_ms: Wall-clock handler duration in milliseconds.
        """
        with self._lock:
            key = (method, path, status)
            # Once the ceiling is reached, a genuinely new label tuple collapses
            # into a single ``<capped>`` bucket rather than growing the maps
            # without bound (see _DEFAULT_MAX_SERIES).
            if key not in self._request_counts and len(self._request_counts) >= self._max_series:
                path = _CAPPED
                key = (method, path, status)
            self._request_counts[key] = self._request_counts.get(key, 0) + 1
            self._duration_sum_ms[path] = self._duration_sum_ms.get(path, 0.0) + duration_ms
            self._duration_count[path] = self._duration_count.get(path, 0) + 1

    def observe_predictions(self, labels: Iterable[str | None]) -> None:
        """Record the outcome of each prediction in one answered request.

        Args:
            labels: The predicted label per input, or ``None`` where the model
                abstained. An abstention is counted on its own, never under a
                label, so the two counters add up to all predictions.
        """
        with self._lock:
            for label in labels:
                if label is None:
                    self._abstentions += 1
                    continue
                if label not in self._predictions and len(self._predictions) >= self._max_series:
                    label = _CAPPED
                self._predictions[label] = self._predictions.get(label, 0) + 1

    def observe_batch_size(self, size: int) -> None:
        """Record how many texts one answered batch request held."""
        with self._lock:
            self._batch_buckets[bisect_left(BATCH_SIZE_BUCKETS, size)] += 1
            self._batch_size_sum += size

    def render(self) -> str:
        """Serialise the current tallies as Prometheus text exposition format.

        A consistent snapshot is taken under the lock and formatted outside it,
        so rendering never blocks concurrent request accounting for longer than
        a dict copy. ``# HELP``/``# TYPE`` headers are always emitted (even with
        no samples) so a scraper sees well-formed, self-describing output.
        """
        with self._lock:
            counts = dict(self._request_counts)
            duration_sum = dict(self._duration_sum_ms)
            duration_count = dict(self._duration_count)
            predictions = dict(self._predictions)
            abstentions = self._abstentions
            batch_buckets = tuple(self._batch_buckets)
            batch_size_sum = self._batch_size_sum

        lines = [
            *_render_requests(counts),
            *_render_durations(duration_sum, duration_count),
            *_render_predictions(predictions),
            *_render_abstentions(abstentions),
            *_render_batch_sizes(batch_buckets, batch_size_sum),
        ]
        return "\n".join(lines) + "\n"


def _header(name: str, kind: str, help_text: str) -> list[str]:
    """The ``# HELP`` and ``# TYPE`` lines that introduce one metric."""
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]


def _render_requests(counts: Mapping[tuple[str, str, int], int]) -> list[str]:
    lines = _header(
        _COUNTER_NAME, "counter", "Total HTTP requests handled, by method, path, and status."
    )
    for (method, path, status), value in sorted(counts.items()):
        labels = (
            f'method="{_escape_label_value(method)}",'
            f'path="{_escape_label_value(path)}",'
            f'status="{status}"'
        )
        lines.append(f"{_COUNTER_NAME}{{{labels}}} {value}")
    return lines


def _render_durations(sums: Mapping[str, float], counts: Mapping[str, int]) -> list[str]:
    lines = _header(
        _DURATION_NAME, "summary", "Request handler duration in milliseconds, summed per path."
    )
    for path in sorted(sums):
        path_label = f'path="{_escape_label_value(path)}"'
        lines.append(f"{_DURATION_NAME}_sum{{{path_label}}} {sums[path]:.6f}")
        lines.append(f"{_DURATION_NAME}_count{{{path_label}}} {counts[path]}")
    return lines


def _render_predictions(counts: Mapping[str, int]) -> list[str]:
    lines = _header(
        _PREDICTIONS_NAME, "counter", "Total inputs given a label, by label, without abstentions."
    )
    for label, value in sorted(counts.items()):
        lines.append(f'{_PREDICTIONS_NAME}{{label="{_escape_label_value(label)}"}} {value}')
    return lines


def _render_abstentions(total: int) -> list[str]:
    lines = _header(_ABSTENTIONS_NAME, "counter", "Total inputs the model abstained on.")
    lines.append(f"{_ABSTENTIONS_NAME} {total}")
    return lines


def _render_batch_sizes(buckets: Sequence[int], size_sum: int) -> list[str]:
    """Render the histogram; Prometheus buckets are cumulative, the tallies are not."""
    lines = _header(_BATCH_SIZE_NAME, "histogram", "Texts per answered batch request.")
    running = 0
    for edge, count in zip((*BATCH_SIZE_BUCKETS, "+Inf"), buckets, strict=True):
        running += count
        lines.append(f'{_BATCH_SIZE_NAME}_bucket{{le="{edge}"}} {running}')
    lines.append(f"{_BATCH_SIZE_NAME}_sum {size_sum}")
    lines.append(f"{_BATCH_SIZE_NAME}_count {running}")
    return lines


__all__ = ["BATCH_SIZE_BUCKETS", "CONTENT_TYPE", "MetricsRegistry"]
