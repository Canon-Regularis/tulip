# Features

Feature extractors for text and for audio. All are scikit-learn transformers: the text
ones take a sequence of strings, and the audio ones a sequence of file paths. The name of
an extractor goes in the `features` block of a [config](configuration.md).

## Text features

| Name | Extractor |
| --- | --- |
| `char_tfidf` | [`make_char_tfidf`](#tulip.features.text.make_char_tfidf) |
| `word_tfidf` | [`make_word_tfidf`](#tulip.features.text.make_word_tfidf) |
| `stylometry` | [`StylometryExtractor`](#tulip.features.text.StylometryExtractor) |
| `affix_frequency` | [`AffixFrequencyExtractor`](#tulip.features.text.AffixFrequencyExtractor) |
| `dialect_keywords` | [`DialectKeywordExtractor`](#tulip.features.text.DialectKeywordExtractor) |
| `phonological_markers` | [`PhonologicalMarkerExtractor`](#tulip.features.text.PhonologicalMarkerExtractor) |
| `phonological_rules` | [`PhonologicalRuleExtractor`](#tulip.features.text.PhonologicalRuleExtractor) |
| `dialect_intensity` | [`DialectIntensityExtractor`](#tulip.features.text.DialectIntensityExtractor) |

`TEXT_FEATURES` is the registry behind these names. `build_text_features` joins any of
them into one transformer.

::: tulip.features.TEXT_FEATURES

::: tulip.features.text.build_text_features

## Vectorizers

::: tulip.features.text.make_char_tfidf

::: tulip.features.text.make_word_tfidf

## Extractors

::: tulip.features.text.StylometryExtractor

::: tulip.features.text.AffixFrequencyExtractor

::: tulip.features.text.DialectKeywordExtractor

::: tulip.features.text.PhonologicalMarkerExtractor

## Phonological rule engine

Bidirectional rewrite rules for the group-defining
[isoglosses](../glossary.md#sound-changes). A per-document `applicable`/`fired`
feature, plus a dialect-to-standard normaliser. The dialect-intensity feature and
the dialect-evidence explainer build on this core.

::: tulip.features.text.PhonologicalRuleExtractor

::: tulip.features.text.load_phonological_rules

::: tulip.features.text.normalize_to_standard

::: tulip.features.text.PhonologicalRule

## Dialect intensity

::: tulip.features.text.DialectIntensityExtractor

## Lexicon and isogloss resources

::: tulip.features.text.load_lexicon

::: tulip.features.text.load_isoglosses

`load_isoglosses` returns `PhonologicalFeature` objects of two kinds.

::: tulip.features.text.PhonologicalFeature

::: tulip.features.text.DigraphRate

::: tulip.features.text.IsoglossPattern

## Audio features

These need the `audio` extra, except `wav2vec2_embeddings`, which needs `speech`.

| Name | Extractor |
| --- | --- |
| `mfcc` | [`MfccExtractor`](#tulip.features.audio.MfccExtractor) |
| `mel_spectrogram` | [`MelSpectrogramExtractor`](#tulip.features.audio.MelSpectrogramExtractor) |
| `pitch` | [`PitchExtractor`](#tulip.features.audio.PitchExtractor) |
| `formants` | [`FormantExtractor`](#tulip.features.audio.FormantExtractor) |
| `energy` | [`RmsEnergyExtractor`](#tulip.features.audio.RmsEnergyExtractor) |
| `zero_crossing_rate` | [`ZeroCrossingRateExtractor`](#tulip.features.audio.ZeroCrossingRateExtractor) |
| `spectral_centroid` | [`SpectralCentroidExtractor`](#tulip.features.audio.SpectralCentroidExtractor) |
| `chroma` | [`ChromaExtractor`](#tulip.features.audio.ChromaExtractor) |
| `wav2vec2_embeddings` | [`Wav2Vec2EmbeddingExtractor`](#tulip.features.audio.Wav2Vec2EmbeddingExtractor) |

`AUDIO_FEATURES` is the registry behind these names. `build_audio_features` joins any of
them into one transformer.

::: tulip.features.AUDIO_FEATURES

::: tulip.features.audio.build_audio_features

::: tulip.features.audio.MfccExtractor

::: tulip.features.audio.MelSpectrogramExtractor

::: tulip.features.audio.PitchExtractor

::: tulip.features.audio.FormantExtractor

::: tulip.features.audio.RmsEnergyExtractor

::: tulip.features.audio.ZeroCrossingRateExtractor

::: tulip.features.audio.SpectralCentroidExtractor

::: tulip.features.audio.ChromaExtractor

::: tulip.features.audio.Wav2Vec2EmbeddingExtractor

## Audio helpers

The steps the extractors share. `DEFAULT_SAMPLE_RATE` is in Hz. `DEFAULT_STATS` are the
statistics that an extractor with a `stats` parameter computes by default, and
`VALID_STATS` are all it accepts. `DEFAULT_CHECKPOINT` is the model that
`Wav2Vec2EmbeddingExtractor` loads by default.

::: tulip.features.audio.load_audio

::: tulip.features.audio.resample

::: tulip.features.audio.lpc_formant_frames

::: tulip.features.audio.pool_features

::: tulip.features.audio.pooled_feature_names

::: tulip.features.audio.DEFAULT_SAMPLE_RATE

::: tulip.features.audio.DEFAULT_STATS

::: tulip.features.audio.VALID_STATS

::: tulip.features.audio.DEFAULT_CHECKPOINT
