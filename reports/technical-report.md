---
# Every number in this report is a marker that reads a committed aggregate.
# Render with: tulip card report reports/technical-report.md --out docs/report.md
sources:
  text_board: benchmarks/results/real-text-leaderboard
  analyses: benchmarks/results/real-text-leaderboard/analyses
  neural_board: benchmarks/results/real-text-neural
  tracked_board: benchmarks/results/real-tracked-leaderboard
  configs: benchmarks/configs
---
# Computational Identification of Polish Dialect Variation: A Technical Report

## Abstract

Polish dialects differ in vocabulary, sound, and word endings, yet there is no
widely used benchmark for telling them apart automatically. This report describes
tulip, an open toolkit for Polish dialect identification, and the benchmark built
with it. Within each comparison, every model is trained and scored on the same
frozen, speaker-disjoint split, so no speaker's voice or wording can leak from
training into testing. On real dialect
prose, the best classical model on character n-grams reaches a macro F1 of
{{ num text_board/provenance.json :: results[0].f1_macro | f3 }}, against
{{ num text_board/provenance.json :: results[experiment=real-text-char, model=majority].f1_macro | f3 }}
for a majority-class floor. Every figure in this report is read from a file
committed beside the benchmark, so it can be traced and checked.

## Introduction

A dialect identifier is useful to dialectologists sorting field recordings, to
speech systems that must cope with regional Polish, and to anyone studying how
the dialects are changing. It is also easy to fool yourself with one. If the same
speakers appear in training and testing, a model can score well by recognising
voices or personal turns of phrase rather than dialect. If the corpora differ in
how they were written down, a model can learn the transcription conventions
instead of the speech.

This report is built to avoid both traps. Splits keep each speaker on one side,
they are frozen and fingerprinted, and every comparison is tested for
significance against a majority-class floor. The sections below cover the corpora
and the protocol, classical against neural models, character against lexical
features, how results grow with more data and carry across corpora, how written
text compares with audio and with transcribed speech, and what drives the
models, how robust they are, and how fairly they treat regions and speakers.

## Corpora

The benchmark uses two collections of dialect material, gathered and transcribed
by Polish dialectologists.

- **Dialekty i gwary polskie (DGP)**, an online compendium from the Department of
  the History of the Polish Language and Dialectology at the University of Warsaw,
  with the Society for the Culture of Language, edited by Halina Karaś. Its texts
  are transcriptions of recorded dialect speech, organised by dialect, region, and
  village.
- **Dialektarium**, a popular-science portal run by the Institute for the
  Linguistic Diversity of the Republic of Poland. Its recordings come from DGP, so
  the two collections share material and speakers.

Neither collection carries a licence that allows redistribution, so neither is
shipped with tulip, and using them depends on the publishers' permission. The
texts stay on the researcher's machine. Only aggregate results and split
fingerprints are published. Informants are identified in the sources by name, so every speaker
identifier used here is a pseudonym, and names never enter the data.

Because Dialektarium republishes DGP recordings, material shared by the two has
to be removed before any split is built, so that no informant can appear on both
sides of a split under two identifiers. The runbook in the documentation covers
this step.

The text experiments use a
{{ num configs/real_text_char.yaml :: split.train | pct0 }} training,
{{ num configs/real_text_char.yaml :: split.validation | pct0 }} validation, and
{{ num configs/real_text_char.yaml :: split.test | pct0 }} test split, grouped by
speaker and stratified by dialect. The test split holds
{{ num text_board/provenance.json :: configs[name=real-text-char].sizes.test | int }}
texts, and the training split
{{ num text_board/provenance.json :: configs[name=real-text-char].sizes.train | int }}.

## Protocol

Every model in a comparison sees the same split. The split is built once from the
corpus, after cleaning and deduplication, by assigning whole speakers to training,
validation, or test. Its content is fingerprinted with a BLAKE2b digest per split,
and that fingerprint is committed, so anyone holding the corpora can rebuild the
split and confirm it is identical.

Models are compared on macro-averaged F1, which weights every dialect equally, so
a high score cannot come from the most common dialect alone. Accuracy, weighted
F1, and calibration (the top-label expected calibration error and the multiclass
Brier score) are reported beside it. Each model's scores carry bootstrap confidence intervals, and
each pair of models is compared with an exact McNemar test on the same test
texts, with Holm correction across the comparisons. A model counts as better than
another only when that test says so.

Results depend on the library versions that produced them, so every board
records the locked versions of numpy, pandas, scikit-learn, and scipy, and boards
with neural models also record the installed torch and transformers. Neural
checkpoints are pinned to one commit on the Hugging Face Hub.

## Classical and neural models

The classical competitors are a majority-class floor, naive Bayes, logistic
regression, a linear support vector machine, and a random forest, each trained on
the same features. On character n-grams, the strongest classical model scores a
macro F1 of
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].point | f3 }}
(bootstrap interval
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].low | f3 }}
to
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].high | f3 }}).

The neural model is HerBERT, a Polish transformer, fine-tuned on the raw texts. It
runs as its own experiment on the same split, with its own majority floor, and
scores a macro F1 of
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].point | f3 }}
(interval
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].low | f3 }}
to
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].high | f3 }}).

The full classical board:

{{ include text_board/leaderboard.md level=3 }}

## Character and lexical features

Character n-grams see sub-word sound changes, such as a dialect's vowel shifts,
while word-level features see whole dialect words. Logistic regression on
character n-grams scores
{{ num text_board/provenance.json :: results[experiment=real-text-char, model=logistic_regression].f1_macro | f3 }},
and on word-level and dialect-keyword features
{{ num text_board/provenance.json :: results[experiment=real-text-lexical, model=logistic_regression].f1_macro | f3 }}.

## Learning curves and transfer

Training on growing shares of the training split shows what more annotation would
buy. With a quarter of the training data, the character model scores
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=0.25].f1_macro | f3 }};
with all of it,
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=1.0].f1_macro | f3 }}.

Training on one corpus and testing on the other checks whether a model learns
dialect or the habits of one corpus. Across the two corpora, the mean transfer
macro F1 is
{{ num analyses/transfer-real-text-char.json :: mean_off_diagonal_f1_macro | f3 }}.

## Text, audio, and transcribed speech

The same dialects can be identified from three kinds of input: written text, the
recorded audio, and the text a speech recogniser produces from that audio. Each is
ranked only against models that share its input.

- Written text, logistic regression on character n-grams:
  {{ num tracked_board/text/provenance.json :: results[experiment=real-text-char, model=logistic_regression].f1_macro | f3 }}.
- Audio, logistic regression on acoustic features:
  {{ num tracked_board/audio/provenance.json :: results[experiment=real-audio-classical, model=logistic_regression].f1_macro | f3 }}.
- Audio, fine-tuned wav2vec2:
  {{ num tracked_board/audio_neural/provenance.json :: results[experiment=real-audio-neural, model=wav2vec2].f1_macro | f3 }}.
- Transcribed speech, logistic regression on character n-grams:
  {{ num tracked_board/transcribed_speech/provenance.json :: results[experiment=real-transcribed-char, model=logistic_regression].f1_macro | f3 }}.

## Contrast, robustness, and fairness

Comparing two dialects feature by feature shows what separates them. Between
Podhale and Silesian texts, the strongest single feature is
{{ num analyses/contrast-podhale-silesia.json :: features[0].feature | raw }},
with a log-odds of
{{ num analyses/contrast-podhale-silesia.json :: features[0].log_odds | f2 }}.

Robustness asks how accuracy holds up as the dialect rewrite rules are applied to
more of each text. On the untouched test texts the character model scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].clean_f1 | f3 }}.
Every rewritten level also lowercases the text and drops its punctuation, so the
effect of the rewrites is read between rewritten levels rather than against the
untouched texts. With a quarter of the eligible tokens rewritten the model scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=0.25].f1_macro | f3 }},
and with every eligible token rewritten it scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=1.0].f1_macro | f3 }}.

Fairness asks whether some regions are served worse than others. Across regions,
the gap between the best and the worst served group is
{{ num analyses/fairness-real-text-char.json :: fairness.dimensions[dimension=region].gap | pct1 }}
of accuracy.

## Limitations

The corpora are small by modern standards, and both come from one research
tradition, so the results describe that tradition's transcriptions as much as the
dialects themselves. The two collections overlap, and any shared material left in
both would make the transfer results look better than they are.

The neural results come from one run on one kind of GPU, with checkpoints pinned
to fixed commits. Other hardware can change neural results in their last digits.
Classical results are reproduced byte for byte on the platform that produced
them, but numerical libraries can differ in their last bits across operating
systems.

Finally, a speaker-disjoint split guards against recognising voices, not against
every shortcut. A model may still pick up how a particular field worker
transcribed speech, and the contrast analysis above is the first place to look for
such signals.
