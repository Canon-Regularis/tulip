# Changelog

All notable changes to tulip are recorded here. The format follows Keep a
Changelog, and the project follows Semantic Versioning.

## [Unreleased]

### Added

- A page that says what is public in tulip and how something is deprecated before it
  changes, and reference pages for the core types, the experiment config, labels and
  geography, models, and visualisation. The existing pages gain the audio features, the
  dataset loaders and every other exported name that was missing.
- `fusion.json` and `hierarchical.json` carry a `format_version`. Files saved without one
  still load.
- A glossary of Polish dialect terms in the docs: the classification, the sound changes
  in the shipped rules, and the Podhale markers. It says what each shipped rule
  covers.
- `/metrics` on the serving app shows what the model does, not only HTTP traffic:
  `tulip_predictions_total` by label, `tulip_abstentions_total`, and a
  `tulip_batch_size` histogram.
- A vulnerability audit: the Audit workflow runs `uv audit` over every package
  in `uv.lock`, both locked versions of numpy, scipy, shap and xgboost included,
  on lock changes and weekly. It fails on an advisory that
  `.github/vulnerability-allowlist.toml` does not accept with a reason, and on an
  accepted one that has since been fixed. `just audit` runs it locally.
- Checkpoint revisions: the transformer text, fine-tuned speech, and wav2vec2
  embedding models take `revision`, and `tulip data transcribe` takes `--revision`,
  so every Hugging Face load can be pinned to one Hub commit. A pinned
  transcription caches separately from an unpinned one.
- Leaderboard suites accept `{name, params}` competitors, so a suite can pin a
  checkpoint; provenance records the params.
- Neural rows, ready for the GPU run: `benchmarks/real_text_neural_suite.yaml`
  (HerBERT) and an `audio_neural` track (wav2vec2) in the real tracked suite, each
  on the classical split with its own majority floor. A neural board's provenance
  records the installed torch, transformers, and torchaudio versions.
- Traceable reports: `tulip card report` renders a template whose every number
  reads a committed aggregate, and refuses a number typed into the prose. The
  technical report template, `reports/technical-report.md`, drafts the corpora,
  protocol, and limitations, and quotes every result through such markers.
- The technical report states its ethics, intended use, and data and code availability,
  and the README and docs home page say what tulip is for and what it must not be used
  for.
- Committed analysis aggregates: `tulip transfer --out` saves the transfer scores
  as JSON, `tulip analyze --aggregates-only` writes subgroup fairness, hierarchical
  credit, and power without any per-sample field or speaker name, `tulip card
  report --check --out FILE` fails when a rendered report is stale, and the
  real-text board's
  `analyses/` folder may hold learning-curve, transfer, robustness, contrast, and
  fairness JSON.
- Running the Release workflow by hand rehearses a release on TestPyPI. It runs
  the same CI and build checks, publishes `<version>.dev<run number>` through
  the `testpypi` environment, and installs it back from TestPyPI to check
  `tulip --version`. It never touches PyPI or creates a GitHub Release.
- Releases attest their wheel and sdist with SLSA build provenance and a
  CycloneDX SBOM of the runtime dependencies locked in `uv.lock`, signed in a
  job of their own. The SBOM is attached to the GitHub Release, and
  `gh attestation verify` checks a downloaded file. The TestPyPI rehearsal
  attests too and verifies the wheel it installs back.
- Community files: a security policy (`.github/SECURITY.md`) with private
  vulnerability reporting, a code of conduct, issue forms for bugs (asking for
  `tulip --version` and `tulip doctor`), features and datasets, and a pull
  request checklist that matches CI.
- The serving guide explains how to run the rate limiter behind a reverse proxy
  with uvicorn's `FORWARDED_ALLOW_IPS`. Without it, every client behind a proxy on
  another machine shares one limit. It also says why `*` lets a client avoid the
  limit, and covers Docker and Hugging Face Spaces.
- Model cards say what a model is for: `tulip card model --spec` takes a YAML file with
  the licence, intended use, training and evaluation data, and limitations, and refuses
  one with `TODO` text unless `--allow-placeholders` is given. Every card also says that
  the model must not be used to identify or profile people. `benchmarks/model-cards/`
  holds a complete spec and one to fill in.
- Intervals on the analyses: every point of the learning curve, every level of the
  robustness sweep, every cross-corpus score, and the mean transfer score now carry
  a 95% bootstrap interval, in the printed tables and in the saved JSON. They are
  drawn as the leaderboard draws its own.
- `tulip crossval` takes a repeatable `--model` to compare several models on the
  same folds, and `--out` to save the scores as JSON. From Python,
  `cross_validate_models` does the same.
- The technical report template quotes the interval or the cross-validation range
  beside its headline scores and explains how to read both, and the runbook has the
  steps that produce them.
- A CLI reference page in the docs, with every command, argument and option. It is
  built from the command line itself, so it always matches the code. `tulip --help` now
  groups the commands into panels such as Workflow, Explainability and Deployment, and
  no help text shows double backticks any more.

### Changed

- A saved model or model registry in a format this tulip does not know is refused with a
  clear error, before anything is unpickled.
- The phonological rule `silesian_final_ch` is now `final_ch_to_k`, because the change is
  Lesser Polish and not Silesian. The `phonological_rules` feature column is renamed with
  it. A saved model keeps the old rules as features until it is retrained. Explanations,
  diagnostics and robustness runs use the new ones at once.
- `tulip registry push` now needs `--spec`, a model-card spec, and `push_to_hub` and
  `hub_readme` need its `ModelCardSpec`. The Hub README gains the licence, the training
  datasets, the new sections, and a table of the recorded metrics. A spec without a
  licence, with a blank section, or with `TODO` text is refused before anything reaches
  the Hub, and a licence the Hub does not know gives a clear error.
- `majority` accepts raw input, so it can be the floor of a `features: []`
  experiment.
- A transformer or speech model given a feature matrix now fails with a clear
  error instead of training on the matrix's printed form.
- `tulip efficiency` counts the parameters of a fine-tuned neural model.
- The real tracked suite and its audio and transcribed-speech configs now say what
  the policy does: only each track's aggregates are committed.
- The release workflow refuses a tag while `CHANGELOG.md` still has unreleased
  entries, or while the release is dated on a day other than the tag's
  (`tulip cite --check --release-date`). Releases now need an annotated tag,
  since only an annotated tag records the day it was made.
- The release workflow cuts the version's notes out of `CHANGELOG.md` while it
  builds, so a release with no notes stops before anything reaches PyPI.
- `tulip registry push` publishes a version as one commit tagged
  `<name>-<version>`, and the README's usage snippet downloads that tag. The
  commit removes files the version does not hold. A version that already has a
  tag is refused unless `--force` is given, a tag that holds a different version
  is never moved, and each push is recorded on the registry entry
  (`tulip registry resolve` lists it). `push_to_hub` now returns
  that `HubPublication` instead of the repository URL.
- `tulip repro verify` and `tulip repro from-scratch` name the top-level fields
  that differ when a drifted file is JSON, for example
  `provenance.json: ... (in results)`, and print each drift on one line.
- The GitHub Actions workflows pin every action to a full commit SHA, call the
  CI workflow with the same-repository `$/` form, and keep the job token out of
  checkouts. Every job has a timeout, the release build and the docs deploy
  restore no pip cache, and only the docs deploy job can write to Pages. CI's
  lint job audits the workflows with zizmor, and Dependabot waits a week before
  proposing a new release.
- CI's docker jobs pull the base image before building. When AWS's registry
  answers `429 Too Many Requests`, they fall back to Google's mirror of Docker
  Hub, then Docker Hub itself, and retry with backoff if all of them fail. One
  rate-limited registry no longer fails the job.
- CI installs the exact versions in `uv.lock` instead of the newest releases, so a
  new release of a dependency no longer breaks unrelated pull requests, and the
  tested versions are the ones the committed boards record. A weekly Canary
  workflow runs the lint, type, test and docs checks against the newest releases.
- A new CI job installs the oldest version of every dependency that
  `pyproject.toml` allows and runs the tests on them. Seven did not work or could
  not be installed, so tulip now needs typer 0.15.4, scikit-learn 1.5, librosa
  0.10.2, soundfile 0.12.1, praat-parselmouth 0.4.2, umap-learn 0.5.5 and
  mkdocstrings 0.27 or newer. With typer 0.12.0, for example, every `tulip`
  command crashed.
- The ruff and mypy pre-commit hooks run the versions in `uv.lock` instead of their
  own, which had fallen behind, so a commit that passes them no longer fails CI
  over a version difference. Dependabot now updates the remaining hooks.
- Ruff checks more rules in CI: among others, no stray `print`, no shadowed builtin,
  no datetime without a timezone, no eager log formatting, and no broad `except` that
  hides an error unless it is marked as intended. A function more complex than today's
  worst, the serving app's `create_app` aside, fails too.
- Both Docker images pin their Python base image by digest, so a commit always builds
  on the same one. Dependabot proposes the newest rebuild of it after a week.
- `tulip crossval` calls its range a 95% range instead of a 95% CI. It holds the
  middle 95% of the fold scores and is not a confidence interval for the mean. The
  numbers are the same.
- The leaderboard's bootstrap counts labels with numpy instead of calling
  scikit-learn once per resample, which makes it far faster. The committed boards
  are unchanged, byte for byte.
- `LearningCurvePoint`, `RobustnessCell`, `LocoResult`, the reports that hold them,
  and `TransferMatrix` have new required fields for the intervals, so code that builds
  them by hand must supply them.
- `datasheet(conformance=...)` takes the `ManifestReport` from `validate_manifest`
  instead of rendered text, and writes only its summary.

### Fixed

- The serving app's `/docs` page shows the API again. With the default security headers
  it was blank, because they block the files it loads. It now loads one exact version of
  Swagger UI, checked against a checksum, under a policy that allows only those files.
  `/redoc` was blank for the same reason and is gone, since it showed the same
  description.
- The phonological rules list the dialects that the University of Warsaw guide gives:
  `mazurzenie` loses Warmia and gains the rest of Lesser Poland and Silesia, and
  `soft_labials` gains Mazovia, Warmia and Masuria, so `tulip isogloss-diagnostics` now
  includes their samples for a regional model. `kaszubienie` also covers the
  spellings `si`, `zi`, `ci` and `dzi` before a vowel. Standard words such as `ziemniak`
  and `mniejszy` no longer count as soft labials once another sound change has altered
  them.
- The reference pages no longer show raw Sphinx markup such as `:class:` in front of a
  name. A name with an entry on a reference page is now a link to it. Many return
  values no longer show a word such as `A` or `Every` from their description as their
  name. The docs build fails if the markup comes back.
- The reference pages show what a function returns as one entry with its full type. A
  description of several lines used to fill one table row per line.
- The real-corpus runbook no longer puts per-sample and per-speaker results into the
  committed benchmark report. `tulip analyze --aggregates-only` now writes Markdown as
  well as JSON, and `tulip card benchmark --bias` refuses an analysis that lists single
  samples or named speakers. The Markdown report leaves out its section of
  highest-confidence errors when the model made none.
- `tulip card report` also refuses a hand-typed number in underscore emphasis, such as
  `_0.83_` or `__0.83__`. Before, only the asterisk form was caught. A number between
  two code spans is now listed once in the error, not twice.
- `tulip card datasheet --manifest` no longer copies sample IDs, audio paths and local
  folders into the datasheet. It embeds a summary with the number of issues of each
  kind, and `tulip data validate` still lists them in full.
- Warnings and `-v` debug lines go to stderr. They went to standard output, so one
  line made `--json` output invalid, and a report saved with `>` could pick up local
  file paths. A script that reads tulip's log lines from standard output must now read
  stderr. `tulip serve` logs its errors to stderr too.
- The LLM baseline treats a reply nested too deeply to decode as JSON, such as thousands
  of opening brackets, as unreadable. It raised `RecursionError` before.
- With `--json`, standard output holds only the JSON. The "written to" line of `--out`
  and `--map` goes to stderr, and `tulip predict --json` returns what `--explain` and
  `--uncertainty` add as the fields `explanation` and `uncertainty`. Before, both came
  as extra text that made the output invalid. If one of these options fails, `predict
  --json` now prints no JSON at all.
- `--json` output saved with `>` on Windows no longer crashes on letters such as `ż`.
  Unless the system itself uses UTF-8 for the output, they are written as JSON escapes.
- `FORCE_COLOR` no longer puts colour codes into `--json` output that goes to a pipe or a
  file.
- Commands such as `tulip explain` and `tulip contrast` no longer crash on Windows when
  their output is saved with `>` and holds a letter such as `ż` or `Δ`. Redirected output
  is now UTF-8, unless you choose another encoding with `PYTHONIOENCODING`. A script that
  read it in the Windows encoding must now read UTF-8.
- A Markdown report saved with `>` is the report's exact text. It was wrapped at 80
  columns, which could cut a table row in two, and `analyze`, `evaluate`, `openset` and
  `data validate` could drop text in square brackets. The file has Unix line endings, as
  with `--out`.
- The `formants` audio feature no longer crashes Python on a clip of only one or two
  samples, such as a damaged file. Clips shorter than one analysis window (25 ms by
  default) are now padded before they reach Praat, so their formant values are not
  comparable with those from earlier runs. Longer clips give the same values.
- The README's Python example runs on a fresh clone. It loaded a config that needs
  corpora you have to acquire first, and now uses the synthetic one.
- `tulip robustness` measures only the dialect rewrites. Above level 0,
  `dialect_intensity_dial` and `standardize` also lowercased the whole text and
  dropped its punctuation, so the slope and breakdown level mixed the two effects.
  They now change only the letters the rules cover. Scores for these two from
  earlier runs are not comparable, and `augment_samples`, which uses the same code,
  now keeps case and punctuation in its copies.
- `tulip serve --registry` and `tulip registry push` hash the stored artifact
  first, and refuse it if its bytes no longer match the digest the registry
  recorded. Before, a model edited or damaged after it was added was unpickled
  or published under a digest it did not have.
- `tulip registry add` copies an artifact into a temporary folder and checks it
  before renaming it into place, so an interrupted copy can no longer sit under
  a digest. A stored copy that fails its digest is replaced, and adding the same
  model again repairs it.
- The registry index, and every report, leaderboard, provenance file, card and
  sidecar written through the shared JSON and markdown writers, is replaced in
  one step through a temporary file, so a crash mid write leaves the old file
  whole instead of a truncated one. Only a destination that cannot be replaced,
  such as `/dev/null` or a folder that refuses the temporary file, is still
  written in place.
- Corpus downloads can no longer hang or quietly change. Direct downloads (the
  NKJP tarball and the text-only Common Voice `validated.tsv`) give up when the
  server sends nothing for 60 seconds instead of waiting forever, and one that
  ends before its announced size is discarded; files fetched through
  `huggingface_hub` keep that library's own timeouts. NKJP-1M now comes over
  https and is checked against a pinned SHA-256, mirrors included, and a file
  that does not match is deleted, not parsed. Every Common Voice download, text
  and audio, reads a pinned commit of the mirror instead of `main`.
- Both Docker images install the exact dependency versions in `uv.lock` and keep
  the lock in the image. Before, they installed whatever was newest on build day,
  and the reproduce image's provenance recorded no versions, so it could never
  match the committed board. CI now runs the reproduce image's default command
  and fails if `provenance.json` or a significance file drifts in anything but
  its metrics, or if either image runs a version the lock does not pin.
- `top_tfidf` and `nearest_examples` explanations, and the ensemble uncertainty
  report, work on a model that uses the `stylometry` feature. They raised
  `NotFittedError` because sklearn took the stateless extractor for unfitted. The
  stateless audio extractors (pitch, and the pooled frame features such as mfcc and
  formants) had the same gap in the uncertainty report.
- `stylometry` and `dialect_keywords` no longer drown TF-IDF. Their values reached
  the hundreds, so logistic regression needed over 1,000 steps and could score below
  TF-IDF alone. A model trained by tulip now sees each of their columns divided by its
  largest training value. New texts are capped at that value, and a column that was
  zero in every training text is ignored.
  `configs/synthetic_text.yaml` trains in 15 steps instead of 1,362, and on the
  committed lexical board naive Bayes rises from 0.356 to 0.785 macro F1 and logistic
  regression from 0.739 to 0.775, while the linear SVM slips from 0.793 to 0.780.
  Naive Bayes with `dialect_keywords` often scores lower than before: over 13 splits of
  `configs/synthetic_text.yaml` its mean F1 falls from 0.785 to 0.745, against 0.703
  for TF-IDF alone.
  **Scores of models with these features are not comparable with earlier runs.** A
  model saved before this change predicts as it did; retrain it to get the scaling.
  `per_tokens` on `dialect_keywords` no longer affects a trained model.
- Linear models finish training on the classical audio features. On synthetic clips,
  formants reach about 3,000 while loudness stays below 0.1, and with harder clips 117
  of 384 fits stopped at the iteration limit. A model trained by tulip now sees each
  audio feature centred and divided by one number, so that all features carry the same
  weight. New clips are capped at the training range, which keeps predictions steadier
  on recordings that are quieter than the training clips. On harder synthetic clips most
  scores rise, by up to 0.13 macro F1, but logistic regression with the features of
  `configs/audio_baseline.yaml` loses about 0.02 when the clips are also noisy. No
  real recording has been tested.
  **Scores of audio models with these features are not comparable with earlier runs.**
  A model saved before this change predicts as it did; retrain it to get the scaling.
  `naive_bayes` no longer accepts any classical audio feature, because the centred
  values can be negative. It already refused MFCCs.
- Logistic regression no longer passes `C` to scikit-learn 1.10 and later, which
  deprecated it for `alpha` and will remove it in 1.14. Configs keep writing `C`
  (or may write `alpha`), and tulip passes `alpha = 1 / C` where scikit-learn
  takes it. The model is the same: identical for `C: 1.0` (every shipped config)
  and other powers of two, and equal to within floating-point rounding otherwise.
  No config or provenance digest changes. A `C` or `alpha` that is not a number,
  such as YAML's `1e-3` (read as text), now gets a clear configuration error. The wav2vec2 embedding model's `head_c` works the same way.
- The LLM baseline no longer turns a reply it cannot read (a refusal, an empty
  or off-format answer) into a confident vote for the first class. By default
  such a text gets the training class frequencies as its probabilities, so
  `predict` picks the majority class; `on_unparseable` can choose `uniform` or
  `error` instead. Self-consistency leaves unread replies out of the vote, so a
  text falls back only when none of its replies names a label. Each prediction
  counts them and logs one warning. The count reaches the evaluation report's
  metadata (`prediction_diagnostics`), so `tulip evaluate`, `benchmark.json` and
  `leaderboard.json`, and a note below the benchmark and leaderboard tables.
  `parse_label` now returns `None` for such a reply. A model saved before this
  change loads and predicts with the default.
- The README that `tulip registry push` publishes, the serving and deployment
  docs, `tulip serve --help` and the load functions' docstrings now warn that a
  saved model is a pickle, so loading one can run any code it contains, and that
  it must come from a trusted source. The serving guide shows how to check a
  downloaded model's digest before anything loads it.
- `tulip serve` limits the length of each text on both text endpoints, so one very
  long text can no longer exhaust the server's memory. A text over 10,000
  characters is a `400`. `TULIP_SERVE_MAX_TEXT_CHARS` changes that limit, up to
  100,000, above which a text is always a `422`. Before, only the 32 MiB request
  body limited it, so a client that sends longer texts must now split them or
  have the limit raised.
- A `422` from `tulip serve` no longer sends the rejected input back, and a text
  with an unpaired surrogate (such as `"\ud800"`) is a `422` instead of a `500`.
  The demo page shows the reason for a `422`.
- Prediction maps have a background again. They used CARTO's tiles, which now
  need an API key and otherwise come back as a placeholder image. Maps now draw
  an outline bundled with tulip: Europe's coasts, the country borders and
  Poland's voivodeship borders, from Natural Earth. It needs no key and no tile
  server, but shows no towns or rivers. `prediction_map` and `confidence_heatmap`
  take `basemap=Basemap(url, attribution)` to draw on tiles of your choice.

## [0.1.0] - 2026-12-04

First public release. tulip is licensed under Apache 2.0; development snapshots
published before this release were MIT.

### Added

- Classification:
  - One `DialectClassifier` API for written text, transcribed speech, and raw
    audio, with probabilities, top-k, and optional abstention on every
    prediction.
  - Classical baselines, including a majority-class floor, plus gradient
    boosting, fastText, transformer text models (HerBERT, Polish RoBERTa,
    mBERT, XLM-R), and neural speech models (wav2vec2, HuBERT, Whisper,
    ECAPA-TDNN, x-vectors), all registered under canonical names.
  - A Claude zero-shot and few-shot baseline (`llm_zeroshot`, `llm_fewshot`)
    with query-adaptive example selection, self-consistency, and a response
    cache that keeps runs reproducible.
  - Ensembles, and teacher-to-student distillation (`tulip distill`).
- Features: text and audio extractors, a dialect-keyword lexicon, phonological
  isogloss rules, and a dialect-intensity score.
- Data:
  - A corpus catalog with loaders for the dialect, standard Polish, and speech
    corpora, manifest validation, and speaker-disjoint splits frozen in split
    locks.
  - Deterministic synthetic text and audio corpora, so the whole pipeline runs
    with nothing to acquire.
  - Hugging Face Hub fetch for BIGOS and Common Voice (`tulip data download`),
    with `--audio` for the clips, `--subset` for BIGOS subsets, and a `--limit`
    that spreads across speakers so a small fetch can still be split. An
    `--audio` re-fetch removes the clips it fetched earlier that no manifest
    names any more, and never touches clips placed by hand. Neither corpus has
    dialect labels, so both default to `family=standard`.
  - An ASR bridge that turns audio into a transcribed-speech manifest
    (`tulip data transcribe`). It reads a manifest or a registered corpus
    (`--dataset`), its `--limit` picks across speakers, and it keeps each
    clip's reference transcript and reports word and character error rates
    against it (`--report`).
- Evaluation and benchmarking:
  - A committed synthetic leaderboard that regenerates byte for byte (all but
    the timings in `leaderboard.json`), checked by `tulip repro verify` and
    `tulip repro from-scratch`.
  - A real-text benchmark suite for locally acquired corpora, whose
    speaker-disjoint splits `tulip repro verify-lock` checks against a split
    lock without redistributing the data, and a family-level config that uses
    NKJP, Common Voice and BIGOS as standard-Polish negatives.
  - Multi-track leaderboards, efficiency metrics (`tulip efficiency`), and
    paired significance tests. A committed tracked board ranks synthetic text
    and synthetic audio separately, each track with its own leaderboard,
    provenance, and significance, and regenerates byte for byte
    (`tulip repro verify --tracks`). Leaderboard models run on one native thread
    each, so a board no longer depends on the core count or on `--jobs`, and
    `tulip repro from-scratch` generates synthetic corpora inside its scratch
    tree.
  - Hierarchical partial-credit metrics, statistical power, and fairness across
    geographic and demographic slices (`tulip analyze --hierarchical`,
    `--power`, `--fairness`).
  - Grouped cross-validation, multi-seed runs, cross-corpus transfer, learning
    curves, and per-isogloss diagnostics.
  - Datasheet and benchmark-report generators (`tulip card datasheet`,
    `tulip card benchmark`), alongside dataset and model cards. A merged build
    gets one datasheet per corpus (`--source`), a report embeds any number of
    them, and every embedded document nests under a single-H1 report. A spec
    that still has TODO placeholders is refused, and `--allow-placeholders`
    renders it as a marked draft instead, which `tulip card benchmark` refuses to
    embed unless it gets the same flag.
- Uncertainty and robustness:
  - Split conformal prediction (`tulip conformal`), selective prediction with a
    risk-coverage curve (`tulip analyze`), and open-set novelty detection
    (`tulip openset`).
  - An aleatoric and epistemic uncertainty split for ensemble models
    (`tulip predict --uncertainty`).
  - A seeded linguistic perturbation engine (`tulip robustness`), which the
    Python API can also use to augment a training set
    (`tulip.data.augment.augment_samples`).
- Explainability and analysis:
  - TF-IDF evidence, LIME, SHAP, attention maps, nearest examples, and named
    dialect phenomena, with predictions drawn on a map of Poland.
  - Corpus-level dialect evidence (`tulip explain-global`) and contrastive
    analysis between two dialects (`tulip contrast`).
  - Multimodal fusion, with a comparison of text-only, audio-only, and fused
    accuracy (`tulip fusion-compare`).
- Learning workflows: active learning (`tulip acquire`, `tulip active-loop`)
  and self-training (`tulip selftrain`).
- Serving and deployment: an HTTP inference service with a demo UI, a
  content-addressed model registry with promotion, `tulip registry push` to the
  Hugging Face Hub, and a ready-to-run serving image (`Dockerfile.serve`).
- Tooling:
  - `tulip doctor` reports which components run on the current install and the
    exact `pip install` for the rest; `tulip cite` prints the citation and
    `tulip cite --check` keeps the version, licence, and release date in step
    across the metadata files.
  - Documentation on GitHub Pages, and a tag-triggered release that runs the
    full CI suite, publishes to PyPI as `tulip-dialect`, and then creates the
    GitHub Release.
  - The layered architecture is enforced by import-linter contracts in CI.

[Unreleased]: https://github.com/Canon-Regularis/tulip/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Canon-Regularis/tulip/releases/tag/v0.1.0
