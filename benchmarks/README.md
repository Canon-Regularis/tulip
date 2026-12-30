# tulip leaderboard

A committed, byte-for-byte regenerable leaderboard for Polish dialect
identification. There is no widely adopted benchmark for this task. Comparable
numbers require everyone to train on identical, frozen, speaker-disjoint splits.
This directory is that shared reference point.

The board regenerated here runs on the offline `synthetic` corpus. The whole suite
regenerates with no downloads and no locally acquired data. The one exception is
the real-text board (see below): its digests and aggregates are committed too, but
only someone holding the real corpora can produce them.

> **What these numbers are not.** `synthetic` is a generated fixture, not real
> speech. The scores measure whether a model can pick up injected lexical markers
> and phonological transforms. They say nothing about real dialect accuracy. The
> suite exists to make the machinery comparable and reproducible, not to claim a
> result.

## Layout

| Path | Purpose |
| :--- | :--- |
| `suite.yaml` | The `LeaderboardSuite`: which configs to run, and which models to apply to each. |
| `tracked_suite.yaml` | A `TrackedSuite`: one ranking per input modality (synthetic text and synthetic audio). See [The tracked board](#the-tracked-board-one-ranking-per-modality). |
| `configs/*.yaml` | Runnable `ExperimentConfig`s (feature "tracks"), one benchmark run each. |
| `datasheets/*.yaml` | The hand-written part of each corpus's datasheet (`tulip card datasheet --spec`). |
| `model-cards/*.yaml` | The hand-written part of a model card: licence, intended use, data, limitations (`tulip card model --spec`, `tulip registry push --spec`). |
| `results/<suite>/` | The committed artifacts (see below). |

The competitor set is classical only (`naive_bayes`, `logistic_regression`,
`linear_svm`, `random_forest`). The suite needs no heavy or optional
dependencies.

## Regenerate

Run from the repository root. The relative config paths in `suite.yaml` resolve
against the working directory.

```bash
tulip leaderboard benchmarks/suite.yaml --out benchmarks/results
```

This trains every `(config, model)` pair on its frozen split. It writes into
`benchmarks/results/<suite-name>/`:

| File | Contents | Deterministic? | Committed? |
| :--- | :--- | :--- | :--- |
| `leaderboard.md` | The ranking table (sorted by macro-F1), with per-model ECE and Brier calibration columns. | Yes | Yes |
| `provenance.json` | Audit record: tulip version, per-config seeds, split sizes and class distribution, fixed-precision per-result metrics (incl. ECE/Brier), and an `environment` block. | Yes | Yes |
| `significance-<experiment>.{md,json}` | Per-experiment paired significance: bootstrap CIs, Holm-corrected McNemar between every model pair, and a "tied with best" grouping. | Yes | Yes |
| `leaderboard.json` | The full raw benchmark dump (round-trips via `load_benchmark`). | No. Carries wall-clock timings. | No (gitignored) |

The ECE and Brier columns come from the suite's `calibration_bins` (10 uniform
bins). Two models can share an accuracy yet differ sharply in how honest their
confidence is. The significance files let you read the ranking correctly. On a
small split, the top few models are often statistically tied.

Trained models, frozen splits, and per-split reports go to each config's
`output_dir` (`artifacts/benchmarks/`, gitignored). Only the deterministic
artifacts are committed.

## The reproducibility guarantee

For a fixed seed and environment, re-running the suite produces byte-identical
`leaderboard.md`, `provenance.json`, and `significance-*` artifacts. Verify with
the built-in gate. It regenerates the suite into a scratch directory and
byte-compares every guaranteed artifact against the committed ones. It exits
non-zero on any drift.

```bash
tulip repro verify benchmarks/suite.yaml
```

For a clean-room check, `tulip repro from-scratch` does the same but redirects
every build output (splits, trained models) into a throwaway directory too, so
the run reads and writes nothing outside it. An exact match then proves the board
depends only on the committed source, not on any pre-existing artifacts tree. The
provided `Dockerfile` runs exactly this in a fresh container:

```bash
docker build -t tulip-repro .
docker run --rm tulip-repro            # reproduce from scratch and diff
```

The image installs the exact dependency versions in `uv.lock`, and keeps the
lock beside the code, because `provenance.json` records the locked versions.

CI runs the same suite twice and diffs the outputs. A hidden nondeterminism (an
unseeded RNG, a dict-ordering leak, a moved generator default) fails the build.
CI also builds the container and runs its default command against the committed
board:

- The installed versions must equal the lock, so a floating dependency fails
  the build.
- `provenance.json` must match in every field except `results`. A missing lock
  empties its `key_dependencies`, and a changed config or split shows up too.
- The `significance-*.json` files must match outside their metric fields
  (`models`, `pairwise`, `best_model`), so a changed seed, `alpha` or resample
  count fails the build.
- The metrics (`leaderboard.md`, the `significance-*` files, and provenance's
  `results`) only warn when they differ. BLAS builds differ across operating
  systems and can move a metric in its last digits. A model that stops at its
  iteration limit before converging can carry that further. No row of the current
  board does, and the board made on Windows also matches byte for byte on Linux.

When a JSON artifact drifts, the report names the fields that differ, for example
`provenance.json: regenerated output differs from the committed artifact (in
results)`. Run the gate on the platform that produced the board for an exact
match of every file.

The guarantee holds by construction:

- **Frozen splits.** Every competitor trains on the same speaker-disjoint split,
  built deterministically from each config's `seed` and `split.seed`.
- **Pinned task difficulty.** Each config pins the generator's `marker_dropout`,
  `noise_level`, and `seed`. It does not inherit library defaults, so a changed
  default cannot silently move the numbers.
- **One native thread per model.** Each model trains and predicts with its BLAS
  and OpenMP pools capped at one thread. A dense product sums in a different
  order on a different number of threads, so without the cap an audio feature such
  as an MFCC changes in its last bits with the machine's core count and with
  `--jobs`. With it, `--jobs 4` and a sequential run write the same bytes.
- **No wall-clock time in the artifacts.** `leaderboard.md` renders only
  `{experiment, model, accuracy, f1_macro, f1_weighted, roc_auc, n_train}`. It
  never renders the nondeterministic `wall_seconds`.
- **Total, stable ordering.** Rows sort by descending macro-F1, ties broken by
  `(experiment, model)`. Reordering the inputs never changes the table.
- **Deterministic serialisation.** `provenance.json` and the significance
  artifacts use sorted keys, no timestamps, no timings, and a fixed float
  precision.
- **Environment pinned from the lockfile.** The `environment` block reads its
  dependency versions from the committed `uv.lock`, not the live interpreter. It
  is identical across machines. A bump to numpy, scipy, scikit-learn, or pandas
  changes it, and the gate flags it, because those versions can move a metric.

`leaderboard.json` is excluded from the guarantee. It keeps raw per-model timings
for reference, so it is gitignored.

## Reading the table

Rows are identified by `(experiment, model)`, not by model alone. A suite trains
every competitor against every config, so the same model name appears once per
track.

The two shipped tracks are a contrast. `char_baseline` uses character n-grams. It
can see the phonological transforms (*mazurzenie*, soft labials).
`lexical_baseline` uses word-level TF-IDF and stylometry. It can see only
whole-word markers. On samples where `marker_dropout` removed those markers, the
lexical track has less to go on, and the leaderboard shows it.

## Rank a single track

To benchmark one config's competitors interactively (Rich table, no committed
artifact):

```bash
tulip benchmark benchmarks/configs/char_baseline.yaml -m naive_bayes -m logistic_regression
```

## The tracked board (one ranking per modality)

A text model and an audio model never see the same input, so one table that
ranks them together would mislead. `tracked_suite.yaml` splits the board into
tracks, each a competition among models that share an input modality: `text`
(the char n-gram config) and `audio` (classical acoustic features on the
`synthetic_audio` corpus). Both corpora are generated offline, so it regenerates
from a clean checkout too. The audio track needs the `audio` extra
(`pip install "tulip-dialect[audio]"`).

```bash
tulip leaderboard benchmarks/tracked_suite.yaml --tracks --out benchmarks/results
```

It writes a combined ranking plus a full board per track, with the same
artifacts and the same guarantee as the single table:

```text
results/synthetic-tracked/
    leaderboard-tracks.md          every track's ranking, one section each
    text/                          leaderboard.md, provenance.json, significance-*
    audio/                         leaderboard.md, provenance.json, significance-*
```

Each track's `provenance.json` names its board and track (`synthetic-tracked/audio`),
and `leaderboard.json` stays uncommitted at every depth. Check it the same way,
with `--tracks`:

```bash
tulip repro verify benchmarks/tracked_suite.yaml --tracks
tulip repro from-scratch benchmarks/tracked_suite.yaml --tracks
```

CI regenerates the tracked suite twice and diffs every track, alongside the
single table. A track directory is an ordinary board, so it feeds the paper-style
report directly:

```bash
tulip card benchmark benchmarks/results/synthetic-tracked/audio --synthetic
```

Each run generates the synthetic audio clips under `data/raw/synthetic_audio/`
from the pinned seed, so a rerun produces the same bytes and leaves the existing
files alone. `tulip repro from-scratch` generates them inside its scratch tree
instead, so it still reads and writes nothing outside it.

`real_tracked_suite.yaml` is the real companion: text from `dialektarium` and
`dgp`, audio from `dialektarium`'s recordings (`configs/real_audio_classical.yaml`),
and the text an ASR system heard in those recordings
(`configs/real_transcribed_char.yaml`). It needs the real corpora, and the
transcribed track needs the manifest from
`tulip data transcribe --dataset dialektarium --out data/raw/dialektarium-asr`
(the `speech` extra). Like the real-text suite, CI never regenerates its board;
once someone holding the corpora has run it, only each track's aggregates
(`leaderboard.md`, `provenance.json`, `significance-*`) are committed, under
`benchmarks/results/real-tracked-leaderboard/<track>/`.

## The real-text track (real corpora, not reproducible)

`suite.yaml` measures the machinery on a generated fixture. `real_text_suite.yaml`
is its scientific companion: the same classical competitor set and feature tracks,
trained on real dialect prose (`dialektarium` + `dgp`) instead of `synthetic`.

The trade is deliberate. Real corpora make the numbers meaningful, but the corpora
cannot be committed and the board cannot be regenerated from a clean checkout,
because acquiring them is a manual, licence-bound step, not code. Only the board's
digests and aggregates are committed, once someone holding the corpora has run it.
tulip cannot fetch either corpus for you:
`dialektarium` (<https://dialektarium.pl/>) and `dgp`
(<https://przewodnik.tmjp.pl/>) are published without a licence-clean bulk source.
Assemble each under `data/raw/<name>/` as a local manifest, following the
acquisition notes in `docs/datasets.md` and `tulip data list`.

Once both corpora are present, run it exactly like the synthetic suite, but point
`--out` at a local directory so you can review the board before committing any of
it:

```bash
tulip leaderboard benchmarks/real_text_suite.yaml --out artifacts/real-text
```

Then copy its `leaderboard.md`, `provenance.json` and `significance-*` files, plus
one split lock per config (`split_lock-real-text-char.json`,
`split_lock-real-text-lexical.json`), into `results/real-text-leaderboard/`. That
directory's README holds the commit policy and the exact copy commands.

There is no `tulip repro verify` for this suite: its inputs are not part of the
repository, so byte-for-byte reproducibility across machines is not claimed.
Instead, anyone holding the corpora checks that their data still produces the
committed split with `tulip repro verify-lock` against a committed lock. The
two feature tracks (`real_text_char`, `real_text_lexical`) mirror the synthetic
char-versus-lexical contrast, so the real board reads the same way.

## Add a competitor or a track

- **New competitor model.** Add its registry name to `suite.yaml`'s `models`. A
  competitor that needs settings takes a mapping instead, for example
  `{name: herbert, params: {revision: <commit sha>}}`; provenance records the
  params with the name.
- **Neural competitor.** A model that reads raw text or audio (HerBERT, wav2vec2)
  needs an experiment with `features: []`, so it gets its own track with its own
  `majority` floor, on a config whose `data` and `split` blocks match the
  classical one's. `real_text_neural_suite.yaml` and the `audio_neural` track of
  `real_tracked_suite.yaml` are laid out this way; pin each checkpoint to a Hub
  commit with `revision`. The neural board's provenance then records the
  installed torch stack under `environment.neural_dependencies`.
- **New feature track.** Add a `configs/<name>.yaml` (mirror an existing one, keep
  `data.datasets` on `synthetic`, and pin its `params`). List it under
  `suite.yaml`'s `configs`.

- **New modality track.** Add a track to `tracked_suite.yaml` with its own `name`,
  `task`, `configs`, and `models`. Every config in a track must share its `task`.

Then regenerate and commit the updated `leaderboard.md`, `provenance.json`, and
`significance-*` files. Run `tulip repro verify benchmarks/suite.yaml` (or
`tulip repro verify benchmarks/tracked_suite.yaml --tracks`) first to confirm the
board still reproduces.
