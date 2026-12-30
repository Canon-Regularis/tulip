# Real-text leaderboard results

This directory holds the committed artifacts of the **real** speaker-disjoint
text benchmark (dialektarium + dgp), produced by
`benchmarks/real_text_suite.yaml`. It is the counterpart to the
`synthetic-leaderboard/` fixture: those numbers are synthetic and prove nothing
about real accuracy; the numbers here are real.

## The commit policy

This is the one place the policy is spelled out; every other document points
here.

- The board is produced locally, by whoever holds the corpora. CI never runs it,
  and it cannot be regenerated from a clean checkout.
- The raw dialektarium and dgp corpora are assembled manually and are **not
  redistributable**, so the data itself is never committed.
- Once the board has been run, its digests and aggregates are committed here, and
  nothing else. They make the benchmark reproducible *in principle* without the
  data.
- Until that first run, this README is the only file in the directory.

## What lives here (digests and aggregates only)

- One split lock per config, named after the config:
  `split_lock-real-text-char.json` and `split_lock-real-text-lexical.json`. Each
  holds the per-split BLAKE2b content fingerprint of that config's frozen
  speaker-disjoint split. The build writes every lock as `split_lock.json` under
  its own config's directory, so the config name is added when it is copied here,
  and the two never overwrite each other. Anyone with the same local corpus can
  rebuild a split and confirm it matches, byte for byte, with
  `tulip repro verify-lock <config.yaml> <split_lock-<config name>.json>`.
- `provenance.json`: the environment (locked library versions), per-config seeds
  and split sizes, class distributions, and the dataset digest, all sorted and
  timestamp-free.
- `leaderboard.md`: the ranked results table (accuracy, macro/weighted F1, ROC
  AUC, calibration), floored by the `majority` baseline.
- `significance-*.md` / `significance-*.json`: the paired bootstrap confidence
  intervals and exact McNemar tests against the floor.

## The analyses (`analyses/`)

The technical report quotes more than the board: learning curves, cross-corpus
transfer, robustness, dialect contrasts, subgroup fairness, and cross-validation.
Their aggregate JSON lives in `analyses/`, written by steps (g) to (l) of the
runbook in `docs/guide/real-corpus.md`:

- `learning-curve-<config name>.json`: accuracy and macro F1 per training fraction,
  with their bootstrap intervals.
- `transfer-<config name>.json`: the train-corpus by test-corpus macro F1 matrix,
  with the interval of each cell and of the mean transfer score.
- `robustness-<config name>.json`: accuracy and macro F1 per perturbation and level,
  with their bootstrap intervals.
- `contrast-<dialect>-<dialect>.json`: per-feature rates and log-odds for a dialect
  pair.
- `fairness-<config name>.json`: written with `tulip analyze --aggregates-only`, so it
  holds the subgroup gaps, hierarchical credit, power, and per-slice metrics, and
  none of the per-sample examples, the risk-coverage curve, or a per-speaker slice.
  The disparity across speakers keeps its gap but not who was best or worst.
- `crossval-<config name>.json`: each model's scores per fold and seed, with their
  mean and range. Besides the two text configs there is one for the neural
  experiment, `crossval-real-text-neural.json`, written by the GPU section of the
  runbook.

Every value is rounded to six decimals, and none of these files names a sample or
a speaker.

## What never lives here

The corpus text, audio, per-sample predictions, or anything from which the raw
data could be reconstructed. The full output of `tulip analyze` lists single samples
and an accuracy per speaker, so it stays local too. The benchmark report,
`docs/benchmark.md`, may hold only the `tulip analyze --aggregates-only` version, or a
written summary that names no sample and no speaker. `tulip card benchmark --bias`
refuses the full output.

`leaderboard.json` is not committed either: it carries wall-clock timings, and
`.gitignore` excludes it anywhere under `benchmarks/results/`.

## Producing and verifying it

```bash
# (1) Run the board locally.
tulip leaderboard benchmarks/real_text_suite.yaml --out artifacts/real-text

# (2) Review it, then copy the board files and each config's split lock here.
cp artifacts/real-text/real-text-leaderboard/leaderboard.md \
    artifacts/real-text/real-text-leaderboard/provenance.json \
    artifacts/real-text/real-text-leaderboard/significance-* \
    benchmarks/results/real-text-leaderboard/
cp artifacts/benchmarks/real-text-char/splits/split_lock.json \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-char.json
cp artifacts/benchmarks/real-text-lexical/splits/split_lock.json \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-lexical.json

# (3) Check that the local data still produces the committed split.
tulip repro verify-lock benchmarks/configs/real_text_char.yaml \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-char.json
tulip repro verify-lock benchmarks/configs/real_text_lexical.yaml \
    benchmarks/results/real-text-leaderboard/split_lock-real-text-lexical.json
```

There is no `tulip repro verify` for this board, because its inputs are not in
the repository. `verify-lock` is the check instead: it confirms the exact split
behind the committed numbers without the data ever leaving your machine.

See `docs/guide/real-corpus.md` for the full runbook and the canonical manifest
schema, and `docs/benchmark.md` for the assembled methodology-and-results report.
