# Evaluation

Metrics, reports, confusion matrices, calibration, and the benchmark surface.
`compute_metrics` turns predictions into a frozen `EvaluationReport`.
`BenchmarkResult` collects per-split reports for one model, so several models can
be compared and saved. Leaderboards and cards render byte-stable markdown.

## Metrics and reports

::: tulip.evaluation.compute_metrics

::: tulip.evaluation.EvaluationReport

::: tulip.evaluation.ClassMetrics

## Confusion matrices

::: tulip.evaluation.confusion_from_report

::: tulip.evaluation.to_dataframe

::: tulip.evaluation.plot_confusion

`NORMALIZE_OPTIONS` lists the values that `normalize` accepts.

::: tulip.evaluation.NORMALIZE_OPTIONS

## Calibration

::: tulip.evaluation.compute_calibration

::: tulip.evaluation.CalibrationReport

::: tulip.evaluation.CalibrationBin

::: tulip.evaluation.reliability_curve

## Benchmarks

::: tulip.evaluation.BenchmarkResult

::: tulip.evaluation.comparison_table

::: tulip.evaluation.to_markdown_table

::: tulip.evaluation.save_benchmark

::: tulip.evaluation.load_benchmark

`BENCHMARK_SCHEMA_VERSION` is the format number that `save_benchmark` writes. See
[the policy](../public-api.md#files-tulip-writes).

::: tulip.evaluation.BENCHMARK_SCHEMA_VERSION

## Leaderboards and cards

::: tulip.evaluation.LeaderboardSuite

::: tulip.evaluation.load_suite

::: tulip.evaluation.run_leaderboard

::: tulip.evaluation.write_leaderboard

::: tulip.evaluation.render_leaderboard_markdown

::: tulip.evaluation.write_significance

::: tulip.evaluation.dataset_card

::: tulip.evaluation.dataset_card_from_splits

::: tulip.evaluation.model_card

::: tulip.evaluation.ModelCardSpec

::: tulip.evaluation.load_model_card_spec

## Traceable reports

`tulip card report` renders a Markdown template whose numbers are markers that
read committed aggregates, so rendering again after a board is regenerated quotes
the new figures. A number typed straight into the prose, or a marker that does not
resolve, fails the render, and `--check --out FILE` fails when FILE is not the
current render, so a stale copy is caught. The technical report template is
`reports/technical-report.md`.

::: tulip.evaluation.report_refs.render_report

::: tulip.evaluation.report_refs.RenderedReport

::: tulip.evaluation.report_refs.find_bare_numbers

::: tulip.evaluation.report_refs.ReportReferenceError

## Multi-track leaderboards

One ranking per input modality. A text model and an audio model never compete on
the same input, so a track is one modality-homogeneous competition, and the
combined artifact keys every row by track, experiment, and model. Running and
rendering reuse the leaderboard machinery, so each track's ranking is
byte-stable exactly as the single table is. Each track also gets a full board of
its own under `<suite>/<track>/` (`leaderboard.md`, `provenance.json`, and
significance), so `tulip repro verify --tracks` can check it and
`tulip card benchmark` can report on it.

::: tulip.evaluation.TrackedSuite

::: tulip.evaluation.load_tracked_suite

::: tulip.evaluation.Track

::: tulip.evaluation.run_tracked_leaderboard

::: tulip.evaluation.TrackResult

::: tulip.evaluation.write_tracked_leaderboard

::: tulip.evaluation.render_tracked_markdown

::: tulip.evaluation.write_tracked_significance

## Efficiency

The cost of a win, alongside its accuracy: median per-sample inference latency,
saved model size, and parameter count. These are machine dependent, so an
`EfficiencyRecord` is written only to its own excluded `efficiency.json` and
never touches the byte-stable leaderboard or provenance.

::: tulip.evaluation.measure_efficiency

::: tulip.evaluation.EfficiencyRecord

::: tulip.evaluation.count_parameters

::: tulip.evaluation.model_size_bytes

::: tulip.evaluation.write_efficiency

## Per-sample predictions

The rigor analyses below share this substrate. `collect_predictions` (in the
pipeline) turns a fitted classifier into a `SplitPredictions`. Each record holds
the gold label, the prediction, the probability row, and slice keys.

::: tulip.evaluation.SplitPredictions

::: tulip.evaluation.PredictionRecord

## Significance

Turns a ranking into claims. Bootstrap confidence intervals per metric. Exact
paired McNemar tests between models on the same split. Holm correction. A "tied
with best" grouping.

::: tulip.evaluation.paired_significance

::: tulip.evaluation.SignificanceReport

::: tulip.evaluation.ModelSignificance

::: tulip.evaluation.MetricCI

::: tulip.evaluation.PairwiseTest

::: tulip.evaluation.mcnemar_exact

## Selective prediction

Scores the abstention trade-off. A risk-coverage curve, AURC, accuracy at a
target coverage, and coverage at a target error.

::: tulip.evaluation.selective_report

::: tulip.evaluation.SelectiveReport

::: tulip.evaluation.SelectivePoint

::: tulip.evaluation.risk_coverage_curve

## Transcription error rates

How faithful an ASR transcript is to the human reference a clip came with: word
and character error rates, after case and punctuation are removed. The
transcribed-speech track is only interpretable alongside these.

::: tulip.evaluation.transcription_report

::: tulip.evaluation.TranscriptionReport

::: tulip.evaluation.SampleErrors

::: tulip.evaluation.edit_distance

::: tulip.evaluation.normalise_for_scoring

## Error analysis

Goes beyond the confusion matrix. Most-confused pairs, hard exemplars, and
per-slice fairness metrics.

::: tulip.evaluation.error_report

::: tulip.evaluation.ErrorReport

::: tulip.evaluation.top_confused_pairs

::: tulip.evaluation.ConfusedPair

::: tulip.evaluation.Exemplar

::: tulip.evaluation.slice_metrics

::: tulip.evaluation.SliceMetric

## Cross-corpus transfer

Train on some corpora, test on another. This shows whether the model learned
dialect or corpus artifacts. Leave-one-corpus-out plus the full transfer matrix,
partitioned by sample source.

::: tulip.evaluation.run_loco

::: tulip.evaluation.CrossCorpusReport

::: tulip.evaluation.LocoResult

::: tulip.evaluation.transfer_matrix

::: tulip.evaluation.TransferMatrix

::: tulip.evaluation.partition_by_source

## Uncertainty decomposition

Split predictive uncertainty into aleatoric (data noise) and epistemic (model
doubt) from ensemble members. `decompose_uncertainty` is a pure function over a
member-probability array; `member_probabilities` extracts that array from a
fitted voting or stacking ensemble.

::: tulip.evaluation.decompose_uncertainty

::: tulip.evaluation.member_probabilities

::: tulip.evaluation.uncertainty_report

::: tulip.evaluation.UncertaintyReport

## Hierarchical metrics

Credit partial family-to-dialect correctness. A wrong dialect in the right
family scores partial credit, which a flat accuracy cannot see. Exact, family,
partial-credit accuracy, and the hierarchical F1.

::: tulip.evaluation.hierarchical_metrics.hierarchical_metrics
    options:
      heading: tulip.evaluation.hierarchical_metrics
      toc_label: hierarchical_metrics

::: tulip.evaluation.HierarchicalReport

## Statistical power

The smallest paired accuracy gap detectable at a given sample size. Inverts the
exact McNemar test, so on small corpora a reader knows which deltas are below
the noise floor.

::: tulip.evaluation.minimum_detectable_effect

::: tulip.evaluation.PowerReport

## Fairness

Subgroup disparity across slices. For each dimension (source, speaker, modality,
length), the best-versus-worst group accuracy gap and ratio, tested with an
unpaired two-proportion test and Holm-corrected. A low-support worst group is
flagged and never headlines.

::: tulip.evaluation.fairness_report

::: tulip.evaluation.FairnessReport

::: tulip.evaluation.DisparityMetric

::: tulip.evaluation.worst_group_gap
