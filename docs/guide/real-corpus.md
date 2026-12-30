# Running the real dialect benchmark

The committed leaderboard runs on a synthetic fixture, so its numbers are not real
dialect accuracy. To produce **real** numbers you assemble the dialektarium and
dgp corpora locally (a licence-bound, manual step tulip cannot automate), then run
the benchmark from your own machine. The raw data never leaves it; only digests
and aggregate metrics are committed, so the benchmark stays reproducible in
principle without redistributing the corpus.

## 1. The manifest schema

Each corpus lives under `data/raw/<name>/` as a `manifest.{csv,tsv,jsonl}` (plus a
`clips/` directory for audio). The canonical columns are:

| Column | Meaning |
| :--- | :--- |
| `id` | Unique sample id. |
| `text` | The transcribed dialect text (one of `text`/`audio_path` is required). |
| `audio_path` | Clip path relative to the manifest, for audio corpora. |
| `speaker_id` | Speaker identifier; drives speaker-disjoint splitting. When absent, a surrogate id is synthesised from the geography columns. |
| `family`, `dialect`, `region`, `village`, `voivodeship` | The label at each taxonomy level; a corpus fills whichever levels it annotated. |

Any other columns are preserved as free-form metadata. In particular **`age` and
`gender`**, if present, are read by the demographic-bias slicing (`age` is bucketed
into bands; already-banded strings such as `thirties` pass through).

Confirm the manifest before building:

```
tulip data validate data/raw/dialektarium/manifest.csv
```

## 2. Build, benchmark, document, verify

The steps below compose the already-tested commands. Run them per corpus for the
datasheets, and once for the combined board.

```
# (a) Run the real board (majority floor + the four classical models).
tulip leaderboard benchmarks/real_text_suite.yaml --out artifacts/real-text

# (b) A datasheet per source corpus. Fill the TODO fields in the prose specs
#     first: the command refuses a spec with any left, and --allow-placeholders
#     only renders a marked draft for a preview. The build merges both corpora,
#     so --source keeps each datasheet to its own corpus's speakers and samples.
tulip data prepare benchmarks/configs/real_text_char.yaml --out artifacts/build/real-text
tulip card datasheet artifacts/build/real-text --source dialektarium \
    --spec benchmarks/datasheets/dialektarium.yaml \
    --out artifacts/real-text/datasheet-dialektarium.md
tulip card datasheet artifacts/build/real-text --source dgp \
    --spec benchmarks/datasheets/dgp.yaml \
    --out artifacts/real-text/datasheet-dgp.md

# (c) The subgroup bias analysis that (d) puts into the report. The leaderboard
#     does not persist per-sample predictions, so train the char config once to
#     write predictions_test.json, then analyse that file. The report is
#     committed, so --aggregates-only leaves out every sample and speaker name;
#     (d) refuses the full analysis, which stays local with the predictions.
tulip train benchmarks/configs/real_text_char.yaml
tulip analyze artifacts/benchmarks/real-text-char/predictions_test.json \
    --fairness --aggregates-only --out artifacts/real-text/bias.md

# (d) The paper-style methodology-and-results report. The board is written one
#     level below --out, under <suite-name>/. A draft datasheet from (b) is
#     refused here too, unless you also pass --allow-placeholders.
tulip card benchmark artifacts/real-text/real-text-leaderboard \
    --datasheet artifacts/real-text/datasheet-dialektarium.md \
    --datasheet artifacts/real-text/datasheet-dgp.md \
    --bias artifacts/real-text/bias.md --out docs/benchmark.md

# (e) Copy the board's digests and aggregates into the committed results
#     directory. Each config writes its lock as split_lock.json under
#     artifacts/benchmarks/<config-name>/splits/, so it gets the config name
#     on the way in and the two locks never overwrite each other.
cp artifacts/real-text/real-text-leaderboard/leaderboard.md \
    artifacts/real-text/real-text-leaderboard/provenance.json \
    artifacts/real-text/real-text-leaderboard/significance-* \
    benchmarks/results/real-text-leaderboard/
cp artifacts/benchmarks/real-text-char/splits/split_lock.json \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-char.json
cp artifacts/benchmarks/real-text-lexical/splits/split_lock.json \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-lexical.json

# (f) The reproducibility check: rebuild each split from your local data and
#     confirm it matches the committed lock. Anyone else holding the same
#     manifests runs the same commands. The lock covers the sample and speaker
#     ids too, so a manifest assembled again from the sources will not match.
tulip repro verify-lock benchmarks/configs/real_text_char.yaml \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-char.json
tulip repro verify-lock benchmarks/configs/real_text_lexical.yaml \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-lexical.json

# (g) What more annotation would buy: train each config on nested fractions of
#     its training split and score every point on the same test split.
A=benchmarks/results/real-text-leaderboard/analyses
mkdir -p $A
tulip learning-curve benchmarks/configs/real_text_char.yaml \
    --out $A/learning-curve-real-text-char.json
tulip learning-curve benchmarks/configs/real_text_lexical.yaml \
    --out $A/learning-curve-real-text-lexical.json

# (h) Does the model learn dialect or corpus? Train on one corpus, test on the
#     other. dialektarium republishes recordings from dgp, so the two share
#     informants. The config's deduplication drops identical texts, but the same
#     informant's other recordings stay in both, so before reading this matrix
#     remove from one manifest every entry whose informant and village also
#     appear in the other. Otherwise the off-diagonal cells partly measure shared
#     speakers, not transfer.
tulip transfer benchmarks/configs/real_text_char.yaml --matrix \
    --out $A/transfer-real-text-char.json

# (i) How does accuracy hold up as dialect rewrite rules reach more of each text?
tulip robustness benchmarks/configs/real_text_char.yaml --out artifacts/real-text
cp artifacts/real-text/robustness-real-text-char.json $A/

# (j) Which features separate two dialects most (one file per pair you report)?
tulip contrast artifacts/benchmarks/real-text-char/splits/train.jsonl podhale silesia \
    --out $A/contrast-podhale-silesia.json

# (k) Subgroup fairness, hierarchical credit and power, as aggregates only: the
#     predictions file from (c) holds per-sample data and stays local.
tulip analyze artifacts/benchmarks/real-text-char/predictions_test.json \
    --fairness --hierarchical --power --json --aggregates-only \
    --out $A/fairness-real-text-char.json

# (l) How far do the scores move with the split? Retrain every model of the suite
#     on 5 speaker-disjoint folds and 3 seeds: 15 runs per model. --jobs trains
#     several folds at once.
for name in char lexical; do
    tulip crossval "benchmarks/configs/real_text_$name.yaml" --k 5 --seeds 0,1,2 \
        --model majority --model naive_bayes --model logistic_regression \
        --model linear_svm --model random_forest \
        --out "$A/crossval-real-text-$name.json"
done
```

Steps (g) to (l) write only aggregate JSON into
`benchmarks/results/real-text-leaderboard/analyses/`: numbers per curve point,
matrix cell, perturbation level, feature, subgroup, or cross-validation fold,
never per sample. Those files are what the technical report quotes (see
`reports/technical-report.md`).

## 3. What to commit

Commit only the digests and aggregates under
`benchmarks/results/real-text-leaderboard/`: one split lock per config
(`split_lock-real-text-char.json`, `split_lock-real-text-lexical.json`),
`provenance.json`, `leaderboard.md`, `significance-*`, and the aggregate JSON that
steps (g) to (l) write under `analyses/`. Once the neural rows exist, also commit
`analyses/crossval-real-text-neural.json` from section 5 step (g), and the track
aggregates that section 5 step (f) copies into
`benchmarks/results/real-text-neural/` and
`benchmarks/results/real-tracked-leaderboard/`. Also commit the
assembled `docs/benchmark.md` and the filled-in datasheets. Never commit the corpus
text, audio, the per-sample predictions, or `leaderboard.json` (it carries
timings). `benchmarks/results/real-text-leaderboard/README.md` is where the policy
is stated in full.

## 4. A note on split viability

Speaker-disjoint splitting needs enough distinct speaker groups per class; with
small corpora and surrogate speaker ids, a 70/15/15 split across several classes
can be tight. `tulip data prepare` fails loudly if a class cannot be split, so run
it first and widen the corpus or coarsen the target level (for example benchmark
at `family` rather than `dialect`) if it does.

## 5. The neural rows (GPU)

HerBERT, wav2vec2, and the Whisper transcription need a GPU; 16 GB is
comfortable at the shipped settings. Every checkpoint is pinned to one Hub commit
(`revision`), so a rerun fine-tunes from exactly the same weights. Install the
`transformers`, `speech`, and `audio` extras (`pip install -e ".[transformers,speech,audio]"`),
with the torch build that matches the card: the `audio` extra decodes the clips
for Whisper and wav2vec2 and runs the classical audio track.

```bash
# (a) Transcribe dialektarium with Whisper, pinned; --cache makes reruns free.
tulip data transcribe --dataset dialektarium --out data/raw/dialektarium-asr \
    --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
    --cache artifacts/asr-cache --report artifacts/real-text/transcription.json

# (b) HerBERT against the classical floor. Each track gets its own significance
#     table against its own majority row.
tulip leaderboard benchmarks/real_text_neural_suite.yaml --tracks --out artifacts/real-text

# (c) wav2vec2 and the rest of the real tracked board.
tulip leaderboard benchmarks/real_tracked_suite.yaml --tracks --out artifacts/real-tracked

# (d) The neural experiment builds the very split the classical one committed.
tulip repro verify-lock benchmarks/configs/real_text_neural.yaml \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-char.json

# (e) Size and speed. The leaderboard keeps no models, so train the neural
#     config once and measure the saved model on the test split.
tulip train benchmarks/configs/real_text_neural.yaml
tulip efficiency artifacts/benchmarks/real-text-neural/model \
    artifacts/benchmarks/real-text-neural/splits/test.jsonl \
    --model herbert --out artifacts/real-text/efficiency-herbert.json

# (f) Copy only each track's aggregates beside the classical board, where the
#     technical report reads them.
for board in real-text/real-text-neural real-tracked/real-tracked-leaderboard; do
    dest=benchmarks/results/$(basename "$board")
    mkdir -p "$dest"
    cp "artifacts/$board/leaderboard-tracks.md" "$dest/"
    for track in artifacts/"$board"/*/; do
        mkdir -p "$dest/$(basename "$track")"
        cp "$track"leaderboard.md "$track"provenance.json "$track"significance-* \
            "$dest/$(basename "$track")/"
    done
done

# (g) The spread of the HerBERT score over 5 folds and 3 seeds. This fine-tunes
#     HerBERT 15 times. --seeds 0 cuts that to 5 runs, and the report still
#     renders. Leave --jobs at 1, so the runs do not compete for the GPU.
A=benchmarks/results/real-text-leaderboard/analyses
mkdir -p $A
tulip crossval benchmarks/configs/real_text_neural.yaml --k 5 --seeds 0,1,2 \
    --out $A/crossval-real-text-neural.json
```

Each neural board's `provenance.json` records the pinned competitors with their
params and, under `environment.neural_dependencies`, the installed `torch`,
`transformers` (and, for speech, `torchaudio`) versions, so the exact CUDA build is
on record. The commit policy is unchanged: only the aggregates of each track
(`leaderboard.md`, `provenance.json`, `significance-*`) and the board's
`leaderboard-tracks.md` go under `benchmarks/results/real-text-neural/` and
`benchmarks/results/real-tracked-leaderboard/`, never models, predictions, or
`leaderboard.json`.
