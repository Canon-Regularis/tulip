# Public API and deprecations

What you can rely on when you use tulip, and how you are told before it changes.

This applies from the first release on PyPI. Until then, anything can change.

## What is public

**Python.** Every name with an entry in the [API reference](reference/index.md), under
the path shown there, and the names you can import from `tulip` itself:
`DialectClassifier`, `DialectFamily`, `DialectLabels`, `ExperimentConfig`, `Explanation`,
`Prediction`, `RegionalDialect`, `Sample` and `__version__`. Everything else is private,
including every name or module that starts with an underscore and all of `tulip.utils`.

**Command line.** Commands, arguments, options, exit codes, and the fields of `--json`
output. A command exits with 0 when it succeeds, and with 1 when it fails, a check does
not pass, or it does not accept a value. It exits with 2 when the command line cannot be
read, such as an unknown option or a missing argument. The layout and wording of text
output can change at any time, so read `--json` from scripts.

**Input files.** The keys of [experiment configs](reference/configuration.md), leaderboard
suites, model card specs and datasheet specs, and the columns of a
[manifest](datasets.md).

**Component names.** The names of corpora, features, models, explainers, perturbations,
fusion strategies and labelling strategies, and the parameters tulip itself defines for
them. Parameters that tulip passes on to a library, such as scikit-learn, follow that
library.

**Files tulip writes.** See [below](#files-tulip-writes).

**The HTTP service.** [Endpoints, request fields and response fields](guide/serving.md),
the `TULIP_SERVE_*` variables, and the names of the metrics.

**Installation.** The names of the extras. A higher minimum version of Python or of a
library comes only in a minor or major release.

### What is not promised

- **Scores and predictions.** A better feature or a fix can change them in any release. To
  repeat a result, pin the version of tulip and of its libraries.
- **Saved models across versions.** A model file is a Python pickle. It is only promised
  to load in the same minor release of tulip (any 0.3.x, for example) with the same
  versions of its libraries. Otherwise train the model again.

## How things change

Versions follow [Semantic Versioning](https://semver.org/).

Before something public is removed, renamed, or changed in a way that breaks working use,
it is deprecated:

1. A minor release deprecates it. It still works, you are told what to use instead, and
   the changelog lists it under "Deprecated".
2. It stays for the rest of that minor release. If 0.3 deprecates something, every 0.3.x
   still has it, and 0.4 is the earliest release that can drop it.
3. Before 1.0, a minor release can then drop it. From 1.0 on, only a major release can. A
   patch release never does.

New names, options, fields and optional parameters are not breaking changes.

There is one exception. A bug or security problem that cannot wait may be fixed without a
deprecation, and the changelog then says what it breaks.

### How you are told

| What is deprecated | Notice |
| --- | --- |
| Python names and parameters | A `DeprecationWarning` that points at your code |
| Options, commands, config keys and component names | A message on stderr when you use it |
| `--json` fields, exit codes, endpoints, metrics, files and extras | The changelog |

Python shows a `DeprecationWarning` only for code you run directly, and in pytest. Run
`python -W default::DeprecationWarning your_script.py` to see them all.

## Files tulip writes

tulip can read these files back. Some carry a format number.

| File | Written by | Format number |
| --- | --- | --- |
| `metadata.json`, next to `model.joblib` | Saving a model | `format_version` |
| `fusion.json` | Saving a multimodal model | `format_version` |
| `hierarchical.json` | Saving a hierarchical model | `format_version` |
| `registry.json` | The model registry | `schema_version` |
| `benchmark.json`, `leaderboard.json` | Benchmarks and leaderboards | `schema_version` |
| `train.jsonl`, `validation.jsonl`, `test.jsonl` | Building splits | none |
| `split_lock.json`, `build_manifest.json` | Building splits | none |
| `report_*.json`, `predictions_*.json` | Training and evaluation | none |
| `provenance.json`, and the results of analyses | Leaderboards and analysis commands | none |

The number goes up when an older release can no longer read the file, or would lose data
by saving it again. A release:

- reads every number up to its own, and drops an old one only after a deprecation,
- refuses a number it does not know, with an error that says so,
- treats a model or registry file without a number as format 1.

A file without a number is covered by the same rules as everything else here: a release
does not stop reading it without a deprecation.

Files that are not in the table, such as `result.json` and Markdown reports, are for
people to read. Their content can change in any release.

Cached transcripts and model replies are not covered. Delete them whenever you like, and
tulip makes them again.
