# Configuration

An experiment is one YAML file. `tulip train FILE` runs it, and the files in `configs/`
are ready to use. `load_experiment_config` reads the same file in Python.

## Every key

This file sets every key there is. A key without "required" can be left out, and then
has the value shown here, except for `features`, which is empty by default. A key that is
not in this file is an error.

```yaml
name: my-experiment         # required; also names the folder under output_dir
seed: 42                    # seeds Python, NumPy and PyTorch when the run starts
task: text                  # text or audio
target: dialect             # family, dialect, region, village or voivodeship

data:                       # required
  datasets:                 # required, at least one
    - name: synthetic       # required; a name from Data, "Dataset loaders"
      params: {}            # options of the loader, and root to set its folder
  root: data/raw            # holds one folder per corpus, named like the corpus
  clean: true               # clean the text first
  deduplicate: true         # drop a text that repeats or nearly repeats another
  min_text_chars: 20        # drop shorter texts; 0 or more

features:                   # leave out for a model that reads raw text or audio
  - name: char_tfidf        # required; a name from Features
    params: {}              # options of the extractor

model:                      # required
  name: logistic_regression # required; a name from Models
  params: {}                # options of the model, such as its own seed

training:                   # only for the fine-tuned models
  batch_size: 16            # 1 or more
  epochs: 3                 # 1 or more
  learning_rate: 2.0e-5     # above 0

split:                      # the three shares add up to 1
  train: 0.70               # above 0 and below 1
  validation: 0.15          # from 0 to below 1
  test: 0.15                # above 0 and below 1
  group_by: speaker_id      # the sample field that never crosses splits
  stratify_by: dialect      # a label level as for target, or null
  seed: 42                  # seed of the split

output_dir: artifacts       # everything the run writes goes here
abstain_threshold: null     # 0 to 1: give no label below this probability
```

Where to find the names and their options:

- corpora: [Data, "Dataset loaders"](data.md#dataset-loaders)
- feature extractors: [Features](features.md)
- models, and which of them are fine-tuned: [Models](models.md#model-names)

## Loading and saving

::: tulip.config.load_experiment_config

::: tulip.config.save_experiment_config

## Config classes

::: tulip.config.ExperimentConfig

::: tulip.config.DataConfig

::: tulip.config.ComponentConfig

::: tulip.config.TrainingConfig

::: tulip.config.SplitConfig
