# Data

The dataset subsystem. The catalog, the dataset loaders, the `DatasetBuilder` (load,
clean, dedup, speaker-disjoint split, persist), manifest and validation helpers, and
the synthetic-corpus generators. See [Datasets](../datasets.md) for acquisition and
the manifest format.

## Building splits

::: tulip.data.DatasetBuilder

::: tulip.data.speaker_disjoint_split

::: tulip.data.DatasetSplits

::: tulip.data.save_splits

::: tulip.data.load_splits

`BUILD_MANIFEST_NAME` is the name of the file (`build_manifest.json`) that describes a
finished build: its settings, counts and labels.

::: tulip.data.BUILD_MANIFEST_NAME

## Catalog and acquisition

::: tulip.data.catalog.catalog
    options:
      heading: tulip.data.catalog
      toc_label: catalog

::: tulip.data.get_dataset_info

::: tulip.data.download_datasets

::: tulip.data.DownloadReport

::: tulip.data.DownloadStatus

## Dataset loaders

One loader per corpus. The name goes in `data.datasets` of a
[config](configuration.md). [Datasets](../datasets.md) says how to get each corpus and
where its files go.

| Name | Loader |
| --- | --- |
| `dialektarium` | [`DialektariumLoader`](#tulip.data.loaders.DialektariumLoader) |
| `dgp` | [`DgpLoader`](#tulip.data.loaders.DgpLoader) |
| `korpus_spiski` | [`KorpusSpiskiLoader`](#tulip.data.loaders.KorpusSpiskiLoader) |
| `mackowce` | [`MackowceLoader`](#tulip.data.loaders.MackowceLoader) |
| `nkjp` | [`NkjpLoader`](#tulip.data.loaders.NkjpLoader) |
| `spokes` | [`SpokesLoader`](#tulip.data.loaders.SpokesLoader) |
| `common_voice_pl` | [`CommonVoiceLoader`](#tulip.data.loaders.CommonVoiceLoader) |
| `bigos` | [`BigosLoader`](#tulip.data.loaders.BigosLoader) |
| `manifest` | [`GenericManifestLoader`](#tulip.data.loaders.GenericManifestLoader) |
| `synthetic` | [`SyntheticLoader`](#tulip.data.loaders.SyntheticLoader) |
| `synthetic_audio` | [`SyntheticAudioLoader`](#tulip.data.loaders.SyntheticAudioLoader) |

`DATASETS` is the registry behind these names.

::: tulip.data.DATASETS

::: tulip.data.loaders.DialektariumLoader

::: tulip.data.loaders.DgpLoader

::: tulip.data.loaders.KorpusSpiskiLoader

::: tulip.data.loaders.MackowceLoader

::: tulip.data.loaders.NkjpLoader

::: tulip.data.loaders.SpokesLoader

::: tulip.data.loaders.CommonVoiceLoader

::: tulip.data.loaders.BigosLoader

::: tulip.data.loaders.GenericManifestLoader

::: tulip.data.loaders.SyntheticLoader

::: tulip.data.loaders.SyntheticAudioLoader

`ManifestBackedLoader` is the base class for a loader of your own. See the
[development guide](../development.md#adding-components).

::: tulip.data.loaders.ManifestBackedLoader

## Reading, cleaning, and deduplication

::: tulip.data.read_samples

::: tulip.data.read_manifest

::: tulip.data.ManifestColumns

::: tulip.data.surrogate_speaker_id

::: tulip.data.TextCleaner

::: tulip.data.deduplicate_samples

::: tulip.data.DedupResult

## Validation

::: tulip.data.validate_manifest

::: tulip.data.ManifestReport

::: tulip.data.ManifestIssue

## Reproducibility

A content fingerprint over a produced split. It makes byte-for-byte
reproducibility verifiable, not just the sizes. `DatasetBuilder.build` writes one
as `split_lock.json` next to the splits; `SPLIT_LOCK_NAME` holds that name.

::: tulip.data.fingerprint_splits

::: tulip.data.SplitFingerprint

::: tulip.data.verify_splits

::: tulip.data.SPLIT_LOCK_NAME

## Synthetic corpora

See [Synthetic corpora](../guide/synthetic-corpora.md) for what they are good for.

::: tulip.data.generate_corpus

::: tulip.data.SyntheticSpec

::: tulip.data.write_synthetic_manifest

::: tulip.data.generate_audio_corpus

::: tulip.data.AudioSyntheticSpec

::: tulip.data.write_synthetic_audio_manifest

## Transcription: the ASR bridge

Turn an audio corpus into a text manifest, producing the transcribed-speech
track the text pipeline trains on directly. Whisper is injectable and results go
through a content-addressed cache; see [Datasets](../datasets.md) for the CLI.

::: tulip.data.transcribe_samples

::: tulip.data.write_transcribed_manifest

::: tulip.data.TranscribeConfig
