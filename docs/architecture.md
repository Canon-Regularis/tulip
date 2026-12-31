# tulip architecture

**tulip** (Polish Dialect Typology and Regional Speech Classification Analysis System)
detects Polish dialects from written text, transcribed speech, and raw audio. This
document is the binding contract between subsystems: module layout, canonical
component names, shared conventions, and public API expectations.

## Design principles

1. **Registry-driven modularity.** Datasets, feature extractors, models, and
   explainers register themselves under canonical string names in a
   `tulip.core.registry.Registry`. Experiment configs reference components by
   name + params. Adding a component never requires touching core code.
   Components declare capabilities as registration `metadata` (e.g. models
   whose constructors accept the shared TrainingConfig knobs register with
   `metadata={"training_aware": True}`). Consumers query `Registry.metadata`
   instead of hardcoding per-component knowledge.
2. **scikit-learn conventions as the lingua franca.** Feature extractors
   implement `fit`/`transform`. Classifiers implement `fit`/`predict`/
   `predict_proba` and expose `classes_`. Neural models wrap themselves in this
   API so classical and deep components are interchangeable in pipelines.
3. **Lazy heavy imports.** Core install stays light. torch, transformers,
   librosa, speechbrain, shap, lime, folium, plotly, matplotlib, fasttext,
   xgboost, lightgbm, datasets MUST be imported only inside functions/methods
   via `tulip.utils.optional.optional_import(module, extra=..., purpose=...)`.
   Module import and registration must never require an optional dependency.
4. **Canonical data types.** Loaders produce `tulip.core.types.Sample`.
   Classifiers produce `Prediction`. Explainers produce `Explanation`. No
   subsystem invents parallel record types.
5. **Reproducibility.** Splits are speaker-disjoint and seeded. Experiments are
   fully declared in YAML. Artifacts are saved with their config and metrics.
   This is what makes tulip usable as a public benchmark.
6. **No runtime scraping.** Dataset loaders read documented local directory
   layouts under `data/raw/<dataset>/`. Acquisition is documented per corpus in
   `docs/datasets.md`. Hugging Face-hosted corpora may use the `datasets`
   library (optional extra `hf`).

## Package layout and ownership

```text
src/tulip/
  core/          # types, registry, interfaces, exceptions        [frozen]
  labels/        # taxonomy (families, dialects), geo centroids   [frozen]
  utils/         # optional imports, io, logging, seeding         [frozen]
  config/        # pydantic experiment schemas + YAML loader      [frozen]
  data/          # dataset catalog, loaders, cleaning, dedup, splitting, builder,
                 # split fingerprint (reproducibility)
  features/
    registries.py  # TEXT_FEATURES / AUDIO_FEATURES registries    [frozen]
    text/          # char/word n-grams, stylometry, affixes, keyword lexicon,
                   # phonological markers + rule engine, dialect intensity
    audio/         # MFCC, mel, pitch, formants, ZCR, centroid, chroma, wav2vec2
  models/
    registry.py    # MODELS registry                              [frozen]
    _common.py     # shared estimator machinery (label encoding, fit
                   # validation, seed reconciliation, argmax-predict mixin,
                   # torch training + batched-softmax inference loops)
    classical.py   # NB, LogReg, LinearSVM, RF, XGBoost, LightGBM
    neural_text.py # HerBERT, Polish RoBERTa, mBERT, XLM-R fine-tuning
    neural_audio.py# wav2vec2, HuBERT, Whisper-encoder, ECAPA-TDNN, x-vectors
    fasttext_model.py
    llm_baseline.py# constrained-choice Claude baseline (cached, offline-reproducible)
    persistence.py # save/load trained pipelines with metadata
  evaluation/    # metrics, EvaluationReport, confusion, calibration, leaderboard,
                 # significance/selective/error-analysis, dataset/model cards
  explain/       # top TF-IDF, LIME, SHAP, attention, nearest examples
  viz/           # folium region map + confidence heatmap, charts, embedding space
  pipeline/      # DialectClassifier facade + experiment runner
  cli/           # typer app (entry point: tulip.cli.app:main)
  serve/         # FastAPI interface for text + audio upload; settings + guards
  deploy/        # content-addressed model registry (versioning, promotion)
```

`_serialize.py` at the package root is the one deterministic JSON writer
(`write_sorted_json`, sorted keys, no timestamps). Every byte-identical
artifact shares it: leaderboard provenance, prediction/significance dumps, split
locks, model sidecars, and the registry index. It sits at the root, not in the frozen
`utils/`, so `data`, `models`, `evaluation`, and `deploy` can all share it
without a dependency cycle.

`_intervals.py`, also at the root, is the one place a score gets its bootstrap
interval. The significance report, the learning curve, the robustness sweep, and
the cross-corpus reports share it, so an interval means the same thing in each,
and the same predictions get the same interval as on the board. It needs only
numpy and pydantic, so `robustness/report.py` stays light to import.

`_distribution.py`, also at the root, is the one place that names the PyPI
distribution, `tulip-dialect`. The import package stays `tulip`. `__version__`
is read through that name, and the install hints are built from it.

Files marked `[frozen]` are foundation-owned: do not modify them. If a frozen
API blocks you, code around it and report the friction in your summary instead
of editing it.

## Canonical component names

Registry names are lowercase snake_case. These names are load-bearing: configs,
docs, and tests refer to them.

- `tulip.data.DATASETS` (`Registry` defined in `tulip/data/registry.py`):
  `dialektarium`, `dgp`, `korpus_spiski`, `mackowce`, `nkjp`, `spokes`,
  `common_voice_pl`, `bigos`, `manifest` (generic CSV/JSONL manifest loader),
  `synthetic` (generated in-process; needs no acquisition, so the toolkit runs
  end-to-end on a fresh clone. See `docs/datasets.md`),
  `synthetic_audio` (the audio analogue: writes deterministic 16 kHz WAV clips
  whose per-class pitch/formants/spectral tilt make the classical audio features
  separable, so the audio path is exercised end-to-end too).
- `tulip.features.TEXT_FEATURES`:
  `char_tfidf`, `word_tfidf`, `stylometry`, `affix_frequency`, `dialect_keywords`,
  `phonological_markers` (sub-lexical isoglosses the whole-word lexicon cannot
  encode: soft-labial clusters, and the sibilant-digraph rate that makes
  mazurzenie legible as a conspicuous *absence*).
- `tulip.features.AUDIO_FEATURES`:
  `mfcc`, `mel_spectrogram`, `pitch`, `formants`, `energy`, `zero_crossing_rate`,
  `spectral_centroid`, `chroma`, `wav2vec2_embeddings`.
- `tulip.models.MODELS`:
  `naive_bayes`, `logistic_regression`, `linear_svm`, `random_forest`,
  `xgboost`, `lightgbm`, `voting`, `stacking`, `herbert`, `polish_roberta`,
  `mbert`, `xlm_roberta`, `fasttext`, `llm_zeroshot`, `llm_fewshot`, `wav2vec2`,
  `hubert`, `whisper`, `ecapa_tdnn`, `xvector`.
- `tulip.explain.EXPLAINERS`:
  `top_tfidf`, `lime`, `shap`, `attention`, `nearest_examples`,
  `dialect_evidence`.

## Module contracts

### tulip.data

- `registry.py`: `DATASETS: Registry` holding `DatasetLoader` **classes**.
- `catalog.py`: declarative `DatasetInfo` metadata for every corpus (tiers 1-4,
  URLs, tasks, contents, label levels) + `catalog()` accessor.
- `manifest.py`: the generic manifest reader (`read_manifest`,
  `ManifestColumns`, `surrogate_speaker_id`) every manifest-backed loader
  delegates to.
- `reading.py`: `read_samples(path)` reads labelled samples back from anything
  tulip writes or documents (split JSONL, manifest file, manifest directory).
  Shared by `tulip evaluate` and library callers.
- `download.py`: `download_datasets(names, root)` fetches corpora whose
  loader is `auto_downloadable` (loaders override `DatasetLoader.download`).
  It returns `MANUAL` reports carrying each remaining corpus's
  `acquisition` steps. Surfaced as `tulip data download`. The batch-wide
  `--audio` and `--subset` flags reach every loader but are dropped for those
  that do not advertise `supports_audio_fetch` or `supports_subset_filter`, so
  a mixed run still fetches everyone's text.
- `loaders/_hub_audio.py`: `extract_tar_clips`, the one place that copies clips
  out of a release archive on the Hub. Both `bigos` and `common_voice_pl` are
  loading-script datasets that `datasets>=4` cannot run, so both read the
  release's plain transcript TSVs with `huggingface_hub`, and their `--audio`
  paths then extract the named clips from the release tarballs. The bytes are
  copied as they are, so fetching needs no audio extra; only reading the clips
  back does.
- `loaders/_stream.py`: `stream_records_to_manifest`, `replace_manifest` and
  `removing_on_failure`, which keep a failed fetch from leaving a partial
  manifest or orphan clips, or destroying a good manifest from an earlier fetch.
- `transcribe.py`: the ASR bridge. `transcribe_samples` runs each clip through
  an injectable Whisper engine (default lazily built from the `speech` extra),
  content-addressed cache included, and `write_transcribed_manifest` writes a
  read_manifest-compatible corpus whose `text` is the transcript. This produces
  the transcribed-speech track the text pipeline trains on directly. Surfaced as
  `tulip data transcribe`.
- `synthetic.py` / `synthetic_audio.py`: deterministic in-memory corpus
  generators (text and 16 kHz WAV audio) so a clean checkout runs offline.
- Loaders subclass `tulip.core.interfaces.DatasetLoader` (`info` property,
  `load(root) -> Iterator[Sample]`). Loaders are generous in what they accept
  (CSV/TSV/JSONL manifests) and strict in what they emit (validated `Sample`s
  with `speaker_id` filled. Synthesise a stable surrogate from available
  metadata when the corpus lacks explicit speaker IDs).
- `cleaning.py`: composable text normalisation (`TextCleaner`): unicode NFC,
  whitespace collapse, quote/dash normalisation, transcription-artifact removal
  (e.g. `[śmiech]`, `...`, annotation markup), optional lowercasing. Preserve
  dialectal orthography. Never strip diacritics or "correct" spelling.
- `dedup.py`: exact dedup on normalised-text hash + near-duplicate detection
  via character-shingle Jaccard similarity. Pure stdlib/numpy.
- `splitting.py`: `speaker_disjoint_split(samples, config: SplitConfig) ->
  DatasetSplits` (named train/validation/test lists). Guarantees zero speaker
  overlap across splits (group-aware). Attempts stratification by the
  configured label level. Deterministic under a fixed seed. Must raise
  `DataError` when a split would be empty.
- `builder.py`: `DatasetBuilder` orchestrating load, clean, dedup, split,
  persist (JSONL per split + a manifest with counts and config hash).

### tulip.features.text

Extractors are sklearn transformers (subclass `TransformerMixin, BaseEstimator`
where sensible) operating on sequences of strings:

- `char_tfidf` / `word_tfidf`: thin, well-defaulted wrappers over
  `TfidfVectorizer` (char_wb 2-5 grams; word 1-2 grams).
- `stylometry`: dense features (sentence length stats, word length stats,
  punctuation frequencies, type-token ratio, hapax ratio, uppercase ratio).
  Expose `get_feature_names_out()`.
- `affix_frequency`: frequencies of word-initial prefixes and word-final
  suffixes (configurable lengths), hashed or vocabulary-based.
- `dialect_keywords`: lexicon-based counts of known dialect marker words. Ship
  a starter lexicon (well-attested markers per dialect, e.g. Podhale "ka/kaj",
  archaic aorist "-ch", Silesian "godać", mazurzenie respellings) as package
  data with provenance comments. Lexicon must be user-extensible via a path
  param.
- `build_text_features(configs: list[ComponentConfig]) -> FeatureUnion` helper. An
  extractor registered with `metadata={"scale": "columns"}` (`stylometry` and
  `dialect_keywords`) is followed by a scaler that divides each column by its
  largest training value, so values in the hundreds do not drown TF-IDF. New texts
  are capped at that value, and a column that is zero in every training text counts
  as zero in them, so they stay within the range the model was trained on. Set the
  flag on a feature with a few columns of large values. Do not set it on one with
  many rare columns, such as `affix_frequency`: scaling blows up the rare ones and
  lowers the scores. Audio features go through the same builder and are scaled in
  another way, described below.

### tulip.features.audio

Extractors take sequences of audio file paths and return fixed-size row
vectors (frame-level features pooled with mean+std by a shared `pooling.py`).
librosa/soundfile/parselmouth imported lazily. Formants fall back to an
LPC-based estimate (scipy) when parselmouth is unavailable. A shared
`loading.py` handles decoding + resampling to 16 kHz mono.

The features come in very different units: on the synthetic clips, formants reach
about 3,000 Hz while loudness stays below 0.1. Every classical extractor therefore registers with
`metadata={"scale": "feature"}`. The builder centres its columns and divides the
whole feature by one number, so that its total variance is 1. Each feature then
carries the same weight in a linear model, and its columns keep their relative
sizes. New clips are capped at the training range, so an unusually quiet recording
cannot decide a prediction by its loudness. `wav2vec2_embeddings` is not scaled,
because that has not been measured. The scaled values can be negative, so
`naive_bayes` cannot use a classical audio feature.

Why not one scale per column, as for text? The low MFCCs vary a lot and carry most
of the signal, and the high ones are small and noisy. Making them equal lowered
the scores. The numbers behind this choice (macro F1, means over 16 corpora each,
tested on unseen speakers) come from synthetic clips that are harder than the
committed ones, where every trained model scores 1.0. "Varied" has voices that differ
more (`jitter: 0.3`), "noisy" differs more still (`jitter: 0.45`) and has ten times
the noise, and "small" is "varied" with 96 clips instead of 128:

| Features | Model | Varied: unscaled, scaled | Noisy | Small |
| --- | --- | --- | --- | --- |
| `synthetic_audio_baseline.yaml` | `logistic_regression` | 0.771, 0.786 | 0.526, 0.582 | 0.655, 0.757 |
| `synthetic_audio_baseline.yaml` | `linear_svm` | 0.681, 0.716 | 0.495, 0.550 | 0.561, 0.688 |
| `audio_baseline.yaml` | `logistic_regression` | 0.790, 0.807 | 0.592, 0.576 | 0.686, 0.764 |
| `audio_baseline.yaml` | `linear_svm` | 0.727, 0.732 | 0.559, 0.568 | 0.665, 0.698 |

With the first feature set, 117 of 384 unscaled fits stopped at the iteration limit
and no scaled fit did. When the test clips are 60% quieter, `logistic_regression` in
the first row scores 0.776, 0.574 and 0.757 with scaling, against 0.614, 0.343 and
0.587 without. Scaling is not better everywhere: the third row loses a little on
noisy clips, and with all eight classical features at once the results are mixed.
No real recording has been tested. Repeat the comparison with
`benchmarks/configs/real_audio_classical.yaml` once the corpus is at hand.

### tulip.models

- `classical.py`: registered factories returning sklearn-compatible
  classifiers. `linear_svm` must wrap `LinearSVC` in
  `CalibratedClassifierCV` so `predict_proba` exists. `xgboost`/`lightgbm`
  guard their imports and encode string labels internally.
- `ensemble.py`: `voting` and `stacking` factories. Each combines several
  registered feature-based models into one estimator. They reuse sklearn's
  `VotingClassifier` and `StackingClassifier` and build the bases through
  `MODELS.create`, so the ensembling logic is not reimplemented.
- `neural_text.py`: `TransformerTextClassifier` (sklearn-style wrapper around
  HF `AutoModelForSequenceClassification`): registered names map to
  checkpoints: herbert `allegro/herbert-base-cased`, polish_roberta
  `sdadas/polish-roberta-base-v2`, mbert `bert-base-multilingual-cased`,
  xlm_roberta `xlm-roberta-base`. Accepts raw texts in `fit(X, y)`.
- `neural_audio.py`: `SpeechClassifier` wrappers: wav2vec2
  `facebook/wav2vec2-xls-r-300m`, hubert, whisper encoder. `ecapa_tdnn` /
  `xvector` via speechbrain embeddings + a light classification head. Accept
  audio paths in `fit(X, y)`.
- `llm_baseline.py`: `LLMClassifier`, a constrained-choice Claude baseline
  registered `llm_zeroshot` and `llm_fewshot` (raw-input, `extra=anthropic`).
  `fit` records the labels and, for few-shot, a seeded set of per-class
  examples; `predict` asks the model for exactly one label id per text.
  Determinism is the hard problem here: an API call is network-bound and current
  models take no temperature, so reproducibility comes from a content-addressed
  `LLMResponseCache` keyed by a digest of the model id, system prompt, and
  messages. A populated cache replays every response byte-identically and
  offline; a cache miss is non-deterministic, so the baseline is kept out of the
  committed suite and never feeds `leaderboard.md`. `anthropic` imports lazily.
  Few-shot exemplar selection is a pluggable strategy (`_llm_exemplars.py`,
  registry `EXEMPLAR_SELECTORS`): `random` (the seeded default) or `similar`
  (per-class char-n-gram nearest neighbours of the query). `self_consistency`
  classifies each text through several prompt variants (a different exemplar set
  each, since the models expose no temperature) and majority-votes.
  A reply that names no label casts no vote and is counted. A text none of whose
  replies names a label gets the row `on_unparseable` chooses (the training class
  prior by default). The counts reach the evaluation report's metadata as
  `prediction_diagnostics` (so `tulip evaluate`, `benchmark.json` and
  `leaderboard.json`) and a note below the benchmark and leaderboard tables. The
  robustness, cross-validation, cross-corpus, learning-curve, distillation and
  active-learning summaries keep only their scalar metrics, so they leave the
  counts out; the log warning still reports them.
- `persistence.py`: `save_model(pipeline, path, metadata)` /
  `load_model(path)` using joblib, storing a JSON sidecar (tulip version,
  config, classes, metrics). joblib files are pickles, so loading one can run
  code. The load functions' docstrings, `tulip serve --help` and the serving guide
  say to load only artifacts from a trusted source.
  [Model file format](#model-file-format) records why models are still pickles.

### tulip.evaluation

- `metrics.py`: `compute_metrics(y_true, y_pred, y_proba=None, labels=None) ->
  EvaluationReport`: accuracy, macro/weighted precision/recall/F1, per-class
  breakdown, macro one-vs-rest ROC AUC (guarded: omit when y_proba is absent
  or a class is missing), confusion matrix.
- `report.py`: `EvaluationReport` pydantic model with `to_markdown()`,
  `save(path)`.
- `benchmark.py`: the benchmark result schema (`BenchmarkResult`), comparison
  tables, and JSON persistence. This is the reporting half of the
  reproducible-benchmark deliverable. The orchestration half (`run_benchmark`,
  training several models over identical frozen splits) lives in
  `tulip.pipeline.experiment`, which layers *above* evaluation.

### tulip.explain

`EXPLAINERS` registry. Implementations satisfy `tulip.core.interfaces.Explainer`
and return `tulip.core.types.Explanation`. `top_tfidf` reads linear-model
coefficients through a fitted sklearn Pipeline. `nearest_examples` retrieves
cosine-similar training samples. `lime`/`shap`/`attention` guard their imports.
`dialect_evidence` attributes the prediction to named linguistic phenomena
(which marker lexemes matched, which isoglosses fired), composed over the shared
lexicon and phonological rule engine.

`aggregate.py`: `dataset_evidence` rolls those per-sample findings up over a
labelled corpus into a `GlobalEvidenceReport`. Each phenomenon is scored by the
class-conditional lift of its most associated gold class, so a linguist can see
which isoglosses actually separate the corpora; low-support phenomena are flagged
and never headline. The evidence is resource-defined, so the roll-up needs no
fitted model and is byte-stable. Reachable as `tulip explain-global DATA`.

The `phonological_rules` engine (`features/text/phonological_rules.py`) is the
domain core those dialectology surfaces share. A single `PhonologicalRule` value
object models each group-defining isogloss as a reversible rewrite. It reports an
`applicable` rate (standard environment present). For a positively
identifiable change, it also reports a `fired` rate (dialectal reflex present).
That is the distinction between "standard" and "dialectal" that a merger's rate
alone cannot make. Running the detectable rules in reverse is the
`normalize_to_standard` dialect-to-standard normaliser. The `dialect_intensity`
feature and the `dialect_evidence` explainer compose over this engine and the
marker lexicon. The lexicon-key to family reconciliation lives once in
`features/text/keywords.py`, shared with the synthetic generator.

### tulip.viz

- `map.py`: folium map builders. `prediction_map(prediction)` highlights the
  predicted region (top-3 shown with graded opacity). `confidence_heatmap(prediction)`
  shades all regions by probability, using `tulip.labels.geo` centroids. Both
  return the folium `Map`, which `save_map(fmap, path)` writes to an HTML file.
- `basemap.py`: what the maps are drawn on. The default is `outline.geojson`,
  bundled with tulip: Europe's land, the country borders and Poland's voivodeship
  borders. It needs no API key or tile server. Free tile servers are a poor
  default: CARTO began to ask for a key, and OpenStreetMap's refuses maps opened
  from disk, because the browser sends no `Referer`. A caller can pass
  `basemap=Basemap(url, attribution)` to use tiles instead. The page still loads
  Leaflet from public script servers. The outline comes from Natural Earth
  (public domain), and `.github/scripts/build_map_outline.py` rebuilds it.
- `charts.py`: probability bar chart, confusion-matrix heatmap (matplotlib or
  plotly, lazy).
- `embedding_space.py`: 2-D projection (t-SNE core, UMAP optional) of sample or
  dialect embeddings for cluster visualisation.

### tulip.pipeline

- `classifier.py`: `DialectClassifier` is the user-facing facade. It composes
  feature configs + model config into one trainable object (`task`, `target`,
  and `abstain_threshold` are constructor arguments). Methods: `fit(samples)`,
  `predict(raw) -> Prediction` (top-k probabilities, abstention below
  `abstain_threshold`), `predict_batch`, `predict_proba`,
  `labelled_batch(samples) -> LabelledBatch` (the public raw-input/label
  pairing used by training and evaluation), `explain(raw, method=...)`
  (routing in `explaining.py`), `save`/`load` via `models.persistence`.
- `experiment.py`: `run_experiment(config: ExperimentConfig) -> ExperimentResult`:
  seed, load+prepare data, split, train, evaluate on validation+test, persist
  model, metrics, splits, and the resolved config under
  `output_dir/<experiment-name>/`. Also `evaluate_samples(classifier, samples)`,
  `collect_predictions(classifier, samples) -> SplitPredictions` (the per-sample
  substrate, sharing one inference pass), and `run_benchmark(config, models)`
  (several models, one frozen split). All three accept an optional
  `calibration_bins` to populate the report's ECE/MCE/Brier block.
- `learning_curve.py`: `learning_curve(config, fractions=...)` trains the
  experiment's model on nested, stratified prefixes of the training split and
  scores each on the identical held-out test split, isolating training-set size
  as the only moving part. Every point carries bootstrap intervals. One seeded
  per-class shuffle makes the fractions nested and the `LearningCurveReport`
  deterministic and byte-stable. Surfaced as `tulip learning-curve`.
- `active_loop.py`: `active_learning_loop(config, strategy=...)` closes the loop
  `active.py` only opens. It treats the training split as the pool and its gold
  labels as the oracle: a stratified seed set is labeled, then each round labels
  a batch chosen by `rank_for_labeling` (or drawn at random for the baseline),
  refits, and scores the held-out test split. The `ActiveLoopReport` is a
  learning curve indexed by annotation budget, deterministic and byte-stable.
  Surfaced as `tulip active-loop`.
- `distill.py`: `distill(teacher=..., transfer=..., test=..., student_model=...)`
  is hard-label knowledge distillation. The teacher labels a transfer pool
  (its probability gates which labels transfer), a small student trains on those
  labels, and the `DistillationReport` puts the student's accuracy retention next
  to the size and latency it costs, reusing `measure_efficiency`. Accuracy fields
  are deterministic; the efficiency block is machine dependent. Surfaced as
  `tulip distill`.
- `isogloss_diagnostics.py`: `isogloss_diagnostics(classifier, samples)` asks
  whether accuracy collapses when a dialect marker is absent. For each detectable
  isogloss it reuses the phonological rule engine to split the samples of the
  dialects it signals by whether the reflex fired, and compares accuracy across
  the split (reusing `collect_predictions` for per-sample correctness). A large
  positive gap means the model reads the marker, not the dialect. Surfaced as
  `tulip isogloss-diagnostics`.

### tulip.cli (typer)

`tulip.cli.app:main` is the entry point. `app.py` is a thin assembler: it imports
the root app from `cli/_context.py` and imports each command group from
`cli/commands/` for its registration side effects. `cli/_context.py` owns the
root app and the seven sub-apps, the consoles, the `_tulip_errors` boundary, and
the shared render helpers. Each module under `cli/commands/` (data, training,
leaderboard, analyze, registry, pipeline, predict, cards, serve, inspect) defines
one cohesive command group and keeps its heavy imports function-local, so `tulip
--help` never pays for scikit-learn. Command groups: `data`
(list/download/prepare/synthesize/synthesize-audio/transcribe/validate; `download
--audio` materialises clips for the loaders that support it, `transcribe` is the
ASR bridge to a text manifest), `train`, `learning-curve`, `active-loop`
(simulate acquire/label/retrain over the training split), `distill` (hard-label
teacher-to-student distillation with an accuracy-versus-cost report),
`isogloss-diagnostics` (accuracy with versus without each dialect marker),
`evaluate`, `predict` (text arg or `--audio` path; `--json`; map export via
`--map out.html`; inline explanations via `--explain <method>`), `explain`
(standalone; the command group the contract lists), `explain-global`
(corpus-level dialect-evidence roll-up ranked by class-conditional lift),
`benchmark`, `leaderboard`
(also emits significance; `--tracks` reads a multi-track suite, ranks each
modality separately, and writes a full board per track), `efficiency` (latency/size/params, an excluded artifact),
`analyze` (selective + error report from a saved
`predictions_<split>.json`; `--hierarchical` adds family/dialect partial credit,
`--power` the minimum detectable effect, `--fairness` the worst-versus-best
subgroup gap, `--aggregates-only` leaves out every sample and speaker name so the
result can be committed), `crossval`, `transfer`, `conformal`, `openset`
(flag inputs unlike any known dialect), `acquire`
(rank an unlabelled pool for annotation), `robustness`
(score a model as its inputs are perturbed), `repro verify`
(regenerate a suite and fail on drift from the committed board) and
`repro from-scratch` (the same, but isolating every build output so the run
depends only on committed source, as the Dockerfile does), `registry`
(add/promote/rollback/ls/resolve/push), `card` (dataset/model), `selftrain`, `serve`.
Discovery and metadata: `doctor` reports which components run now and what to
install; `models list` / `features list` / `explainers list` show each registry
with availability; `cite` prints BibTeX or APA. Rich tables for human output.
Redirected output is UTF-8 on every platform, and a redirected Markdown report is
its exact text, with no wrapping. `PYTHONIOENCODING` can choose another encoding,
except for the `card` commands, which always write UTF-8.
`--json` for machine output: standard output then holds one JSON document and
nothing else, and a "written to" note goes to stderr. (`analyze --out` writes the
document to the file instead, so nothing is printed.) `predict --json` adds an
`explanation` field with `--explain` and an `uncertainty` field with
`--uncertainty`. `data validate`, `repro verify`, and `cite --check` exit
non-zero on failure so they can gate CI.

Each component declares its optional extra once, in its registration `metadata`
(for example `metadata={"extra": "transformers"}`). `_doctor.py` reads it back
with `Registry.metadata`, so the availability report holds no per-component
knowledge. `_cite.py` reads `CITATION.cff` and `.zenodo.json` and checks both
against the `pyproject.toml` version, which is the single source of truth. It
also holds the release-time checks behind `cite --check --release-date`, which
the release workflow runs: they refuse a `CHANGELOG.md` with entries above the
version's own section (normally under `[Unreleased]`), and a release dated on
any day but the tag's.

### tulip.evaluation (benchmark surface)

- `leaderboard.py`: `LeaderboardSuite` + `run_leaderboard`/`write_leaderboard`
  over the untouched `run_benchmark`. `leaderboard.md` and `provenance.json` are
  deterministic (no timestamps, no `wall_seconds`), so a committed leaderboard
  regenerates byte-identically. It asks `run_benchmark` to cap each model's
  native thread pools at one thread (`blas_threads=1`), because a dense product
  such as an MFCC's changes in its last bits with the thread count, and so with
  the core count and `--jobs`. Rows are keyed by `(experiment, model)`. The
  board carries ECE/Brier columns when the suite sets `calibration_bins`, and
  `write_significance` emits per-experiment paired-significance artifacts. Each
  config's provenance also carries a `dataset_digest`: the combined content hash
  of the split lock its build wrote, so a silent change to the underlying data is
  caught the same way an edited config or lexicon is (deterministic, so it does
  not threaten the byte-stable guarantee; `null` when no split lock is on disk).
- `tracks.py`: `TrackedSuite`/`Track` layer one ranking per input modality (text,
  audio, transcribed speech) on top of the leaderboard machinery, reusing
  `run_leaderboard` and `render_leaderboard_markdown` unchanged. The combined
  `leaderboard-tracks.md` keys every row by `(track, experiment, model)` and is
  byte-stable like the single table. Each track is also written as a full board
  under `<suite>/<track>/` by the same `write_leaderboard` and
  `write_significance`, with provenance naming `<suite>/<track>`. Reachable as
  `tulip leaderboard --tracks`, and checked by `tulip repro verify --tracks`, whose
  comparison walks the board's subdirectories.
- `efficiency.py`: `measure_efficiency` records the cost of a win (median
  per-sample inference latency, saved model size, best-effort parameter count) as
  an `EfficiencyRecord`. These are machine dependent, so they are written only to
  an excluded `efficiency.json`, decoupled from the leaderboard run: nothing
  machine dependent can leak into `leaderboard.md` or `provenance.json`. Reachable
  as `tulip efficiency`.
- `_provenance_env.py`: the deterministic `environment` block for provenance:
  Python floor + key dependency versions read from the committed `uv.lock` (not
  the live interpreter) + content digests of the configs and lexicons.
- `predictions.py`: `SplitPredictions` / `PredictionRecord`: the per-sample
  substrate (gold, prediction, probability row, self-describing slice keys) the
  three rigor analyses below share. Built by
  `tulip.pipeline.experiment.collect_predictions`.
- `significance.py`: `paired_significance`: bootstrap CIs per metric, exact
  Holm-corrected McNemar between models on the identical paired split, and a
  "tied with best" grouping. SciPy-free (`math.comb`), seeded, deterministic.
- `selective.py`: `selective_report`: risk-coverage curve, AURC, accuracy at a
  target coverage, coverage at a target error, over the abstention the
  classifier already ships.
- `error_analysis.py`: `error_report`: most-confused pairs, hard exemplars, and
  per-slice (source/speaker/length/modality) fairness metrics.
- `cross_corpus.py`: `run_loco` (leave-one-corpus-out) and `transfer_matrix`
  (full train-by-test grid), partitioned by `Sample.source`, with a bootstrap
  interval on every score and on the mean across corpora. This measures
  whether a model learned dialect or corpus artifacts. The pipeline imports are
  lazy, so there is no import cycle.
- `cards.py`: `dataset_card` / `model_card` render byte-stable markdown from
  artifacts the toolkit already writes (`build_manifest.json`, `metadata.json`,
  `report_<split>.json`).
- `model_card_spec.py`: `ModelCardSpec`, the YAML fields of a model card that no
  artifact records (licence, intended use, data, limitations, ethics). Its fixed
  notices rule out identifying or profiling people on every card, and
  `require_publishable` refuses a spec that is not ready for the Hub.
- `_prose_spec.py`: what the model-card spec and the datasheet spec share: the
  YAML loader, the refusal of `TODO` placeholders, and the draft banner.

### tulip.pipeline (semi-supervised)

- `selftrain.py`: `self_train` grows a classifier from a labelled seed set using
  confident pseudo-labels, so label-less dialect material (e.g. unannotated
  field recordings) contributes.
  Knobs live in a module-owned `SelfTrainConfig`. `ExperimentConfig` is frozen
  and forbids extra fields.
- `active.py`: `rank_for_labeling` ranks an unlabelled pool by acquisition score
  so a fixed annotation budget buys the most signal (ranking only, not a
  labelling UI). Strategies self-register in a `STRATEGIES` registry, each owning
  its own parameters, so a new strategy is a class plus a decorator with nothing
  central to edit: `least_confidence`, `margin`, `entropy`, and the dialect-aware
  `intensity_gated` (uncertainty times dialect intensity, to skip standard
  Polish). Ranking is pure over the fitted model and the pool, ties broken by
  sample id. Reachable as `tulip acquire`.

### tulip.pipeline (classifier composition)

`protocols.py` defines `SamplePredictor`: one method, `predict_samples(samples)
-> list[Prediction]`. It exists because the classifiers below **must not**
subclass `DialectClassifier`. `predict_batch` guarantees every `Prediction` has
`level == self.target` over a single modality. Each of these violates one of
those postconditions, so relating them by a common protocol instead of by
subclassing is what keeps them substitutable without inheriting a contract they
cannot honour. `DialectClassifier` satisfies the protocol via a `predict_samples`
adapter.

- `hierarchical/`: `HierarchicalDialectClassifier` composes one
  `DialectClassifier` per `LabelLevel` (coarse to fine). It returns the finest
  prediction a `BackoffPolicy` accepts, so `Prediction.level` varies per sample.
  With `mask_to_coarse`, a dialect row is projected onto the predicted family by
  the chain rule. It is rescaled to `P(family) · P(dialect | family)`, not
  renormalised to 1. So a child can never out-confidence its parent. A
  family with no dialects (`standard`) forces a backoff instead of a guess.
  Policies (`ConfidenceThreshold`, `MarginThreshold`, `NotAbstained`,
  `AlwaysAccept`, `AllOf`/`AnyOf`) are frozen value objects behind a one-method
  protocol.
- `calibrated.py`: `CalibratedClassifier` wraps any classifier with a
  `ProbabilityCalibrator` fitted on a **held-out** split. It applies
  `abstain_threshold` to the *calibrated* top probability. An uncalibrated
  cutoff does not mean what it looks like.
- `conformal.py`: `ConformalClassifier` wraps a fitted classifier by
  composition, like `calibrated.py`. It fits a split-conformal threshold on a
  held-out split and emits a `ConformalPrediction` label set that covers the
  truth at least `1 - alpha` of the time. `mondrian=True` uses a per-class
  threshold for class-conditional coverage.
- `openset.py`: `OpenSetClassifier` composes over a fitted `ConformalClassifier`
  and reuses its `thresholds()`: a row whose every class is excluded from the
  conformal set conforms to no known dialect and is flagged novel. `evaluate`
  treats a test sample whose gold dialect is not in the training vocabulary as
  truly novel, so the ground truth is built in, and reports known coverage,
  false-novelty and detection rates, and the novelty AUROC.
- `crossval.py`: `run_cross_validation` runs grouped, stratified K-fold CV over
  several seeds and aggregates each metric to a mean and the range holding the
  middle 95% of the fold scores. `cross_validate_models` compares several models
  on the same folds, which `tulip crossval --model ... --out` saves as JSON.
  Folds are speaker-disjoint. The folding reuses sklearn's
  `StratifiedGroupKFold`.
- `fusion/`: `MultimodalClassifier` fuses a text and an audio classifier via a
  `FusionStrategy` (weighted average, maximum, logarithmic pooling). It aligns
  their classes to the sorted union and degrades to whichever modality a sample
  carries. `TaskType` is frozen, so this is composition, not a
  `MULTIMODAL` enum member. (Both `hierarchical/` and `fusion/` are packages: a
  leaf `policies`/`strategies` module plus the classifier, so the value-object
  families are testable without the classifier stack.)

### tulip.evaluation (calibration)

- `calibration.py`: `compute_calibration` returns a `CalibrationReport` with
  top-label ECE, MCE, and the multiclass Brier score (range `[0, 2]`).
  `EvaluationReport.calibration` is opt-in via `compute_metrics(...,
  calibration_bins=N)` so existing artifacts stay byte-identical.
- `tulip.models.calibration`: `TemperatureScaling` (on `log p` as surrogate
  logits: softmax is invariant to the additive constant), `IsotonicCalibrator`,
  and `IdentityCalibrator` as a Null Object.
- `uncertainty.py`: `decompose_uncertainty` splits predictive entropy into
  aleatoric (mean member entropy) and epistemic (mutual information, BALD) from a
  member-probability array. It is a pure function; `member_probabilities`
  extracts the array from a fitted voting or stacking ensemble, whose members
  already share the class order. Reachable as `predict --uncertainty`.
- `hierarchical_metrics.py`: `hierarchical_metrics` credits partial
  family-to-dialect correctness using `family_for`. A wrong dialect in the right
  family earns `PARTIAL_CREDIT_WEIGHT`; it also reports family accuracy and the
  hierarchical F1 (micro-F1 over each label augmented with its family). Labels
  outside the taxonomy score credit only on an exact match. Reachable as
  `analyze --hierarchical`.
- `power.py`: `minimum_detectable_effect` inverts the exact McNemar test over
  discordant pairs (via `math.comb`, no SciPy) to report the smallest paired
  accuracy gap detectable at a sample size. Reachable as `analyze --power`.
- `fairness.py`: `fairness_report` extends `slice_metrics` into a disparity
  summary, the best-versus-worst group accuracy gap and ratio per dimension. The
  two groups are disjoint, so the gap is tested with an unpaired two-proportion
  z-test (`math.erfc`, no SciPy), Holm-corrected across dimensions. A worst group
  below the support floor is flagged and never headlines (`worst_group_gap` and
  `max_gap` prefer a reliable dimension). Reachable as `analyze --fairness`.
- `_identities.py`: what identifies a sample or a speaker in an analysis.
  `ErrorReport.aggregates` and `FairnessReport.aggregates` leave it out, and
  `benchmark_report` refuses a bias analysis that `identifying_content` finds it in.
  It recognises what `analyze` writes, not a name in hand-written prose. The
  reports take their table headers from it, so the check knows their columns.

### tulip.serve (FastAPI)

`create_app(model_path) -> FastAPI`. Endpoints: `POST /predict/text` (JSON
body), `POST /predict/text/batch` (a list of texts), and `POST /predict/audio`
(multipart upload). All three return pydantic-native `Prediction` JSON (with the
`abstained` flag) plus `X-Tulip-Version`/`X-Model-Target`/`X-Model-Classes`
headers. `GET /health` returns model identity, class count, and abstention config.
`GET /metrics` returns Prometheus text exposition (dependency-free): requests and
latency from the middleware, and predictions per label, abstentions and batch
sizes from the predict handlers. Labels come from the model's fixed class list,
so the number of series stays bounded. `GET /` is a self-contained demo UI
(inline SVG Poland map + probability bars). One HTTP middleware assigns/echoes an
`X-Request-ID`, times each request (`X-Process-Time-Ms`), records the request
metrics, and emits one structured log line per request.

`create_app` also takes optional `model_version`/`model_digest` (stamped as
`X-Model-Version`/`X-Model-Digest`) and installs the guards from
`ServeSettings.from_env()`. `serve/settings.py` reads `TULIP_SERVE_*` into a
frozen model. `serve/_guards.py` provides one small ASGI middleware per concern
(bearer auth, token-bucket rate limit, concurrency cap, a pre-buffer body-size
ceiling that fixes the `/predict/audio` memory-exhaustion DoS, security headers)
plus Starlette's reused `CORSMiddleware`. `install_guards` adds them *inside* the
observability middleware, so a guard-rejected request is still timed, counted,
logged, and carries the security/CORS headers. Two caps live in the text
endpoints instead: `max_batch` and `max_text_chars`. Each has a fixed ceiling in
the request schema (422) and a lower configurable limit in the handler (400),
both applied before the classifier runs. A 422 leaves out the rejected input.

### tulip.deploy

`ModelRegistry(root)` is a content-addressed store *above* `save_model`/
`load_model` (it reuses the persisted format verbatim). `add` copies an artifact
into `<root>/artifacts/<sha256>/` (deduplicating on digest) and appends an
immutable `RegistryEntry` read from the sidecar. `promote`/`rollback` move a
version through `staging -> production -> archived` via a per-name promotion
stack (so "previous production" is unambiguous). `resolve("name@production")`
returns the entry the serving layer binds to. The index (`registry.json`) uses
the shared deterministic JSON writer, so the same operation sequence reproduces
byte-identical bytes, and that writer replaces files atomically. `add` builds
each artifact copy in a temporary folder and renames it into place only once it
hashes to its digest, replacing a stored copy that no longer does.
`verified_path(entry)` hashes the stored folder again and raises `DataError` on a
mismatch; `tulip serve --registry` and `push_to_hub` load or upload only through
it.

`hub.py`: `push_to_hub(registry, reference, repo_id=..., spec=...)` publishes a resolved
entry to the Hugging Face Hub as one commit: the artifact directory unchanged
(so a `snapshot_download` loads with `DialectClassifier.load`), a README
rendered from the model card with the registry provenance (version, stage,
digest, tag) and a warning that the model is a pickle to load only from a
trusted publisher, and deletions of every other file but `.gitattributes`. The
`ModelCardSpec` gives the README its licence and its hand-written sections, and an
incomplete one is refused before the first Hub call. It tags
that commit `<name>-<version>` (`hub_tag`), pins the README's usage snippet to
the tag, refuses to move an existing tag unless forced, and records the push as
a `HubPublication` on the registry entry. Credentials are resolved by
`huggingface_hub` itself; tulip never reads or stores a token. Reachable as
`tulip registry push`; needs the `hf` extra.

### tulip.robustness

`run_robustness(config, *, perturbations)` trains one model, then re-scores the
test split perturbed at each level of each perturbation, returning a
`RobustnessReport` grid of macro-F1, with bootstrap intervals, by perturbation and
level. Perturbations self-register in `PERTURBATIONS` (built from
`core.registry.Registry`, so the frozen `features/registries.py` is untouched): `dialect_intensity_dial` and
`standardize` rewrite a seeded fraction of tokens through the phonological rules
(the ones behind `apply_rules` and `normalize_to_standard`), so a level is a real
move along the standard-to-dialect axis; `asr_noise` and `typo_noise` stress the
surface. Each changes only the letters it targets and leaves the rest of the text,
with its case, punctuation and spacing, as it was. Level 0 is identity, so a curve
anchors at the clean baseline and its slope measures the perturbation alone.
Seeds derive from `(perturbation seed, level index)` and the report rounds to
`ROBUSTNESS_FLOAT_DIGITS`, so `robustness-<name>.{md,json}` regenerate byte for
byte. `data/augment.py` `augment_samples` reuses the same engine to grow a
training set; it imports the engine lazily, so `import tulip.data` stays light.

## Model file format

**Decision (December 2026): every model stays a joblib pickle.** If tulip later
adopts a format that never unpickles, it should be weights-only (arrays plus a
JSON config that tulip's own code turns back into a model), not skops.

### What was compared

[skops](https://skops.readthedocs.io/en/stable/persistence.html) 0.16.0 and a
weights-only prototype, against joblib 1.6.0. The setup was Python 3.12,
scikit-learn 1.9.1, xgboost 3.3.0 and lightgbm 4.6.0, on the synthetic corpus
(648 training and 216 held-out texts). Each model used tulip's default parameters,
except `n_jobs=2` for the boosting models, with three feature sets: `char_tfidf`;
`word_tfidf`, `dialect_keywords` and `stylometry`; and the five extractors of
`configs/text_svm.yaml`. `linear_svm` was also tried with isotonic calibration. No
config in the repository uses `xgboost` or `lightgbm`, so their feature sets are an
assumption. The audio extractors were not measured.

Each of these files was loaded in a process that had not saved it. In every case
the probabilities, labels and class order on the held-out texts were identical to
the original model's. `random_forest` was compared with `n_jobs=1`, because its
threads add up the trees in no fixed order.

skops loads only types on a trusted list. For each model it needs these, on top of
the types it trusts by default:

| Model | Types to trust | Weights-only |
| --- | --- | --- |
| `naive_bayes`, `logistic_regression` | none | yes |
| `linear_svm` | `_CalibratedClassifier`, and `_SigmoidCalibration` for sigmoid calibration (both private to scikit-learn) | yes, sigmoid and isotonic |
| `random_forest` | `sklearn.tree._tree.Tree` | not tried |
| `xgboost` | `LabelEncodedClassifier`, `XGBClassifier`, `xgboost.core.Booster` | not tried |
| `lightgbm` | `LabelEncodedClassifier`, `LGBMClassifier`, `lightgbm.basic.Booster`, `collections.OrderedDict` | not tried |

`dialect_keywords`, `stylometry` and `affix_frequency` each add their own class.
`dialect_keywords` and `stylometry` also add `BoundedMaxAbsScaler`, and
`dialect_keywords` adds `builtins.frozenset`.

Size in KB, then the fastest save and load in milliseconds, with the
`configs/text_svm.yaml` features and sigmoid calibration:

| Model | joblib (today) | joblib, `compress=3` | skops, deflated | weights-only |
| --- | --- | --- | --- | --- |
| `naive_bayes` | 521 / 40 / 10 | 193 / 56 / 12 | 249 / 401 / 222 | 92 / 27 / 9 |
| `logistic_regression` | 309 / 40 / 15 | 166 / 49 / 9 | 228 / 342 / 157 | 145 / 23 / 10 |
| `linear_svm` | 738 / 36 / 15 | 313 / 61 / 12 | 381 / 447 / 267 | 286 / 153 / 29 |
| `random_forest` | 5995 / 224 / 139 | 1277 / 357 / 75 | 1788 / 2655 / 1160 | |
| `xgboost` | 1487 / 91 / 79 | 173 / 151 / 41 | 231 / 588 / 241 | |
| `lightgbm` | 2380 / 240 / 39 | 863 / 421 / 48 | 875 / 1238 / 256 | |

The times come from a busy laptop, and repeat runs often differed by several times,
so only the large gaps mean anything. The first load in a process is slower.

The corpus is small, and a real one has a far larger vocabulary. A single run on
random pseudo-words (42,471 terms, logistic regression) shows how the formats grow.
skops writes an entry for every term, so its file took 34.8 MB (1.4 MB deflated),
against 2.1 MB for uncompressed joblib and 0.8 MB for weights-only, which is
compressed. Weights-only was the slowest to load there: 3.1 s, against 0.3 s for
joblib and 1.5 s for skops.

### Why not skops

Its strong point is coverage: it saved and loaded all six models with no
tulip code. Weights-only would leave the tree models on pickle. Against that:

- **For the tree models it stops code, not crashes.** A decision tree file with an
  out-of-range node index loaded once `Tree` was trusted, and `predict` then
  crashed the process. This is why skops does not trust `Tree` by default.
  [XGBoost](https://github.com/dmlc/xgboost/blob/master/doc/security.rst) and
  [LightGBM](https://github.com/microsoft/LightGBM/blob/master/SECURITY.md) both
  advise testing or running models you do not trust in an isolated environment.
- **It cannot reload three of tulip's extractors.** `phonological_markers`,
  `phonological_rules` and `dialect_intensity` hold compiled regular expressions.
  skops saves them without an error, then fails to load the file. tulip could store
  the pattern text instead, but would need a test for every extractor.
- **It is one more dependency**, and a trusted list to review whenever tulip,
  scikit-learn or a boosting library renames a class.

### Why not weights-only yet

It gave the smallest files, partly because it keeps only what prediction needs. It
adds no dependency and has no trusted list, because the file cannot name a type.
But every extractor and model needs its own code to save, rebuild and validate. The
prototype took about 100 dense lines with no validation and without the three
extractors above, so a finished version would be several times that, for three of
the six models. It also rebuilds `linear_svm` from the same two private scikit-learn
classes, so a rename would break it too, unless tulip does the calibration
arithmetic itself.

### Why not now

With either format, old pickles have to keep loading, so a model from the Hub is
only safer with an option that refuses pickles. tulip has published no model yet, so
nobody would benefit today. The best argument for changing now is that few saved
models exist. That saves little, because the files that do exist must keep loading
either way.

Look at this again when tulip publishes a model, when users need to load models
from people they do not know, or when files must load across scikit-learn versions.
Neither joblib nor skops is meant for that last case, and it was not tested for any
format.

### Models that were not tested

The neural text and speech models, `fasttext`, the `voting` and `stacking`
ensembles, `majority` and the LLM baselines were not tested with either format, and
stay on joblib. Until a format is adopted, the only protection is to
[load only models you trust](guide/serving.md#only-load-models-you-trust).

### What a new format has to change

- `save_model` and `load_model`: `load_model` does not check `format_version` today.
  It has to pick the loader from it and refuse a version it does not know.
- The model file needs a new name, so that an older tulip reports a missing
  `model.joblib`. Saving over a model in the other format has to remove the old file.
- `artifact_digest` and the registry's copy handle exactly `model.joblib` and
  `metadata.json`. Digests of existing models must not change.
- The pickle warnings in the Hub README, the docs and the docstrings.
- The LightGBM entry in `.github/vulnerability-allowlist.toml`, whose reason relies
  partly on every saved model being a pickle that the user already trusts, if the
  format covers `lightgbm`.

## Conventions (enforced)

- Python >= 3.11. `from __future__ import annotations` in every module. Full
  type hints on public APIs. PEP 604 unions (`str | None`).
- Ruff: line length 100, rule set in `pyproject.toml`. Run
  `ruff format` + `ruff check` on your files before finishing.
- Google-style docstrings on every public module/class/function. Explain
  *why* where non-obvious. Do not narrate the code.
- Logging via `tulip.utils.logging.get_logger(__name__)`. Never `print` in
  library code (CLI/serve output via rich/typer is fine). Log lines go to
  stderr; standard output is for a command's result.
- Errors: raise subclasses of `TulipError` (`DataError`,
  `ConfigurationError`, `MissingDependencyError` via `optional_import`).
- Randomness always flows from an explicit seed. Use
  `numpy.random.default_rng(seed)`, never module-level global state.
- Paths are `pathlib.Path`. IO is UTF-8. Keep everything Windows-safe (no
  `/tmp`, no POSIX-only calls, no filenames differing only by case).
- Tests: pytest, files flat under `tests/` with area-prefixed unique names
  (`test_data_*.py`, `test_features_text_*.py`, ...). Tests requiring optional
  deps guard with `pytest.importorskip`. Every module ships tests for its
  pure-Python logic. Heavy-model tests are construction/config tests plus
  `slow`-marked smoke tests.
