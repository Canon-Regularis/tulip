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
and that fingerprint is committed, so anyone holding the same manifests can rebuild
the split and confirm it is identical.

Models are compared on macro-averaged F1, which weights every dialect equally, so
a high score cannot come from the most common dialect alone. Accuracy, weighted
F1, and calibration (the top-label expected calibration error and the multiclass
Brier score) are reported beside it. Each model's scores carry bootstrap confidence intervals, and
each pair of models is compared with an exact McNemar test on the same test
texts, with Holm correction across the comparisons. A model counts as better than
another only when that test says so.

One split gives one score, so the scores quoted in the sections below come with a
range of one or both of two kinds. A bootstrap interval redraws the test texts
with replacement and covers the middle {{ lit 95% }} of the scores that gives. It
shows how far a score depends on which texts were tested. A cross-validation range
trains the model again on other speaker-disjoint folds of the same corpus, with one
or more seeds, and covers the middle {{ lit 95% }} of the fold scores. It shows how
far a score depends on the split as well. Each fold trains on a larger share of the corpus
than the frozen split does, so the average over folds can sit above the score on
the split. Outside the paired tests, two scores are read as different only when
their intervals do not overlap.

Results depend on the library versions that produced them, so every board
records the locked versions of numpy, pandas, scikit-learn, and scipy, and boards
with neural models also record the installed torch and transformers. Neural
checkpoints are pinned to one commit on the Hugging Face Hub.

## Classical and neural models

The classical competitors are a majority-class floor, naive Bayes, logistic
regression, a linear support vector machine, and a random forest, each trained on
the same features. On character n-grams, the strongest classical model is
{{ num text_board/significance-real-text-char.json :: models[0].model | raw }},
with a macro F1 of
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].point | f3 }}
(bootstrap interval
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].low | f3 }}
to
{{ num text_board/significance-real-text-char.json :: models[0].metrics[metric=f1_macro].high | f3 }}).
Over
{{ num analyses/crossval-real-text-char.json :: n_runs | int }}
cross-validation runs, the classical model with the best average is
{{ num analyses/crossval-real-text-char.json :: models[0].model | raw }},
at
{{ num analyses/crossval-real-text-char.json :: models[0].metrics[metric=f1_macro].mean | f3 }}
(range
{{ num analyses/crossval-real-text-char.json :: models[0].metrics[metric=f1_macro].low | f3 }}
to
{{ num analyses/crossval-real-text-char.json :: models[0].metrics[metric=f1_macro].high | f3 }}).

The neural model is HerBERT, a Polish transformer, fine-tuned on the raw texts. It
runs as its own experiment on the same split, with its own majority floor, and
scores a macro F1 of
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].point | f3 }}
(interval
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].low | f3 }}
to
{{ num neural_board/text_neural/significance-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].high | f3 }}).
Over
{{ num analyses/crossval-real-text-neural.json :: n_runs | int }}
cross-validation runs it averages
{{ num analyses/crossval-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].mean | f3 }}
(range
{{ num analyses/crossval-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].low | f3 }}
to
{{ num analyses/crossval-real-text-neural.json :: models[model=herbert].metrics[metric=f1_macro].high | f3 }}).

The full classical board:

{{ include text_board/leaderboard.md level=3 }}

## Character and lexical features

Character n-grams see sub-word sound changes, such as a dialect's vowel shifts,
while word-level features see whole dialect words. Logistic regression on
character n-grams scores
{{ num text_board/provenance.json :: results[experiment=real-text-char, model=logistic_regression].f1_macro | f3 }},
and on word-level and dialect-keyword features
{{ num text_board/provenance.json :: results[experiment=real-text-lexical, model=logistic_regression].f1_macro | f3 }}.
Cross-validated on the same folds, the character model averages
{{ num analyses/crossval-real-text-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].mean | f3 }}
(range
{{ num analyses/crossval-real-text-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].low | f3 }}
to
{{ num analyses/crossval-real-text-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].high | f3 }}),
and the lexical one
{{ num analyses/crossval-real-text-lexical.json :: models[model=logistic_regression].metrics[metric=f1_macro].mean | f3 }}
(range
{{ num analyses/crossval-real-text-lexical.json :: models[model=logistic_regression].metrics[metric=f1_macro].low | f3 }}
to
{{ num analyses/crossval-real-text-lexical.json :: models[model=logistic_regression].metrics[metric=f1_macro].high | f3 }}).

## Learning curves and transfer

Training on growing shares of the training split shows what more annotation would
buy. With a quarter of the training data, the character model scores
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=0.25].f1_macro | f3 }}
(interval
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=0.25].intervals[metric=f1_macro].low | f3 }}
to
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=0.25].intervals[metric=f1_macro].high | f3 }});
with all of it,
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=1.0].f1_macro | f3 }}
(interval
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=1.0].intervals[metric=f1_macro].low | f3 }}
to
{{ num analyses/learning-curve-real-text-char.json :: points[fraction=1.0].intervals[metric=f1_macro].high | f3 }}).

Training on one corpus and testing on the other checks whether a model learns
dialect or the habits of one corpus. Across the two corpora, the mean transfer
macro F1 is
{{ num analyses/transfer-real-text-char.json :: mean_off_diagonal_f1_macro | f3 }}
(interval
{{ num analyses/transfer-real-text-char.json :: mean_off_diagonal_interval.low | f3 }}
to
{{ num analyses/transfer-real-text-char.json :: mean_off_diagonal_interval.high | f3 }}).

## Text, audio, and transcribed speech

The same dialects can be identified from three kinds of input: written text, the
recorded audio, and the text a speech recogniser produces from that audio. Each is
ranked only against models that share its input.

- Written text, logistic regression on character n-grams:
  {{ num tracked_board/text/provenance.json :: results[experiment=real-text-char, model=logistic_regression].f1_macro | f3 }}
  (interval
  {{ num tracked_board/text/significance-real-text-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].low | f3 }}
  to
  {{ num tracked_board/text/significance-real-text-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].high | f3 }}).
- Audio, logistic regression on acoustic features:
  {{ num tracked_board/audio/provenance.json :: results[experiment=real-audio-classical, model=logistic_regression].f1_macro | f3 }}
  (interval
  {{ num tracked_board/audio/significance-real-audio-classical.json :: models[model=logistic_regression].metrics[metric=f1_macro].low | f3 }}
  to
  {{ num tracked_board/audio/significance-real-audio-classical.json :: models[model=logistic_regression].metrics[metric=f1_macro].high | f3 }}).
- Audio, fine-tuned wav2vec2:
  {{ num tracked_board/audio_neural/provenance.json :: results[experiment=real-audio-neural, model=wav2vec2].f1_macro | f3 }}
  (interval
  {{ num tracked_board/audio_neural/significance-real-audio-neural.json :: models[model=wav2vec2].metrics[metric=f1_macro].low | f3 }}
  to
  {{ num tracked_board/audio_neural/significance-real-audio-neural.json :: models[model=wav2vec2].metrics[metric=f1_macro].high | f3 }}).
- Transcribed speech, logistic regression on character n-grams:
  {{ num tracked_board/transcribed_speech/provenance.json :: results[experiment=real-transcribed-char, model=logistic_regression].f1_macro | f3 }}
  (interval
  {{ num tracked_board/transcribed_speech/significance-real-transcribed-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].low | f3 }}
  to
  {{ num tracked_board/transcribed_speech/significance-real-transcribed-char.json :: models[model=logistic_regression].metrics[metric=f1_macro].high | f3 }}).

Each of these scores comes from one split, and the ones on audio and transcribed
speech were not cross-validated, so a small gap between them proves nothing.

## Contrast, robustness, and fairness

Comparing two dialects feature by feature shows what separates them. Between
Podhale and Silesian texts, the strongest single feature is
{{ num analyses/contrast-podhale-silesia.json :: features[0].feature | raw }},
with a log-odds of
{{ num analyses/contrast-podhale-silesia.json :: features[0].log_odds | f2 }}.

Robustness asks how accuracy holds up as the dialect rewrite rules are applied to
more of each text. On the untouched test texts the character model scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].clean_f1 | f3 }}
(interval
{{ num analyses/robustness-real-text-char.json :: baseline.intervals[metric=f1_macro].low | f3 }}
to
{{ num analyses/robustness-real-text-char.json :: baseline.intervals[metric=f1_macro].high | f3 }}).
The rewrites change only the letters the rules cover and keep each text's case,
punctuation and spacing, so any difference from that score is their effect. With a
quarter of the eligible tokens rewritten the model scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=0.25].f1_macro | f3 }}
(interval
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=0.25].intervals[metric=f1_macro].low | f3 }}
to
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=0.25].intervals[metric=f1_macro].high | f3 }}),
and with every eligible token rewritten it scores
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=1.0].f1_macro | f3 }}
(interval
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=1.0].intervals[metric=f1_macro].low | f3 }}
to
{{ num analyses/robustness-real-text-char.json :: curves[perturbation=dialect_intensity_dial].cells[level=1.0].intervals[metric=f1_macro].high | f3 }}).

Fairness asks whether some regions are served worse than others. Across regions,
the gap between the best and the worst served group is
{{ num analyses/fairness-real-text-char.json :: fairness.dimensions[dimension=region].gap | pct1 }}
of accuracy.

## Limitations

The corpora are small by modern standards, and both come from one research
tradition, so the results describe that tradition's transcriptions as much as the
dialects themselves. The two collections overlap, and any shared material left in
both would make the transfer results look better than they are.

The bootstrap intervals treat the test texts as independent of each other, but
texts by one speaker resemble each other, so the intervals are likely too narrow.
Only the text models were cross-validated. The audio and transcribed-speech
scores, like the learning curve, transfer, and robustness figures, come from
models trained once.

The neural results come from one kind of GPU, with checkpoints pinned to fixed
commits. Other hardware can change neural results in their last digits.
Classical results are reproduced byte for byte on the platform that produced
them, but numerical libraries can differ in their last bits across operating
systems.

Finally, a speaker-disjoint split guards against recognising voices, not against
every shortcut. A model may still pick up how a particular field worker
transcribed speech, and the contrast analysis above is the first place to look for
such signals.

## Ethics and intended use

**Speakers and consent.** The texts come from people who were recorded talking to
researchers. This project recorded nobody, and it holds no record of what the
speakers agreed to. The recordings were made to document the dialects, so
training models on them is a new use of that speech. Permission from a publisher
covers the rights to the texts. It is not the same as consent from the speaker.

**Pseudonyms.** Names are left out of the data, and each speaker gets a made-up
identifier. That does not make anyone anonymous. The sources publish details such
as informants' names, birth years, and villages, and in a small village a birth
year alone can point to one person. For this reason the texts stay private, and
neither this report nor any file it quotes names a speaker or gives a prediction for
a single text.

**Intended use.** The models are for research on Polish dialects: sorting and
exploring transcriptions, studying which features set the dialects apart,
comparing methods, and testing how well speech and language tools cope with
regional Polish. A person should check any label before relying on it.

**Out of scope.** A dialect hints at where a person comes from, and so at their
background. The models must not be used to identify, track, or profile people, or
to guess where someone is from. They must not be used to make or support a
decision about a person, for example in hiring, policing, border control, housing,
or credit. The scores in this report say nothing about whether such a use would
work. They measure texts, not people: someone may speak several dialects, change
how they speak with the listener, or speak the dialect of a place they never lived
in.

**Errors may not be shared equally.** The fairness analysis above measures how far
accuracy differs between regions. In any use beyond research, the speakers of the
worst served region would carry more than their share of the mistakes.

**Effect on dialect communities.** Speakers of dialects have often been told that
their speech is wrong. A label from these models is a guess about where a way of
speaking belongs, never a judgement of how well someone speaks. The label set also
draws sharp borders where real speech changes gradually, and it should not be
quoted as evidence of where a dialect begins or ends. It lists Kashubian and
Silesian beside the dialects of Polish because it follows the traditional
classification of Polish dialectology. Kashubian is recognised in Polish law as a
regional language, and whether Silesian is a language or a dialect is debated. The
labels take no side. The
[glossary](https://canon-regularis.github.io/tulip/glossary/) explains these terms.

## Data and code availability

**The corpora.** The corpora cannot be shared with this report, because neither
publisher offers a licence that allows it. A reader who wants to use them needs
written permission from the publishers. The
[dataset guide](https://canon-regularis.github.io/tulip/datasets/#tier-1-dialect-corpora-with-fine-grained-geography)
lists what each site says about its terms, whom to ask, and how to lay out the
files.

**The models.** No model trained on these corpora is released with this report. A
trained model can hold pieces of its training texts, such as the character
sequences a TF-IDF model stores, so sharing one would need permission too.

**The results.** Every aggregate this report quotes is committed in the
[code repository](https://github.com/Canon-Regularis/tulip) under
`benchmarks/results/`: the ranked tables, the significance tests, and the analysis
files. The provenance file of every board records a digest of the data split behind
each experiment, and the full fingerprints of the written-text splits are committed
too. None of these files holds a whole text, a speaker's name, or a prediction for a
single text.

**Checking a written-text split.** Anyone who holds the same manifest files can
rebuild the split and run `tulip repro verify-lock` with the committed fingerprint,
which confirms that it is the split behind the results. The corpora alone are not
enough. The fingerprint also covers the sample identifiers and the speaker
pseudonyms, so a manifest put together again from the same sources will not match.
The [benchmark guide](https://canon-regularis.github.io/tulip/guide/real-corpus/)
gives every step, from the manifests to the files this report quotes.

**The code.** tulip is open source under the Apache {{ lit 2.0 }} licence and is
published on PyPI as `tulip-dialect`. The classical text board was produced with
version {{ num text_board/provenance.json :: tulip_version | raw }}, and the
provenance file of every board records its version of tulip and of the main
libraries.

**Without the corpora.** The repository also holds a benchmark on generated text.
It needs no download, and anyone can compare their own run with the committed
results by using `tulip repro verify benchmarks/suite.yaml`. An exact match is only
expected on the kind of system that produced them, since a score can differ slightly
on another. The scores say nothing about real dialects.
