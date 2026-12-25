# Datasets: acquisition and local layout

tulip never scrapes web pages at runtime. You acquire each corpus locally, under
its licence, and place it under `data/raw/<name>/`. Start with:

```bash
tulip data download --all
```

This fetches every corpus that has a licence-clean automatic source. Today that
means:

- **NKJP.** GPL tarball, parsed to a manifest.
- **Common Voice PL.** Text and metadata TSV from a CC0 mirror.
- **BIGOS.** From the Hugging Face Hub. It is gated, so accept its conditions and
  authenticate first (`hf auth login` or `HF_TOKEN`).

The command prints the exact manual steps for every other corpus. A failing
download does not stop the others. Most dialect corpora have no bulk download, so
the usual path is: get the material, assemble a manifest (one row per sample),
and let the loaders read it. `tulip data list` shows what tulip can find locally.

Three flags shape a fetch. `--limit N` caps how much each loader pulls, which is
what makes a smoke run tractable. Release transcripts list each speaker's
recordings together, so rather than the first N rows, `--limit` picks one row
per speaker in turn. A small fetch then still spans many speakers, which tulip's
speaker-disjoint splits need. `--audio` additionally materialises audio clips
for the loaders that can fetch them (`bigos` and `common_voice_pl`); it is a
no-op for the rest, so `--all --audio` still fetches everyone's text. The full
audio corpora run to tens of GB, so always pair `--audio` with `--limit`.
`--subset NAME` limits a BIGOS fetch to one of its source corpora, and can be
repeated:

```bash
tulip data download bigos --audio --subset pwr-viu-unk --limit 500
```

Because a corpus already present on disk is skipped, add `--force` to re-fetch a
text-only corpus with its audio, or to add another BIGOS subset.

A re-fetch with `--audio` replaces the clips as well as the manifest. Once the
new manifest is in place, tulip removes each clip an earlier fetch wrote that no
manifest in the corpus folder mentions any more, so `clips/` keeps no clip tulip
fetched that nothing uses. It only ever removes clips it fetched itself: each
`clips/` folder lists those in a `.tulip-fetched` file, so clips you unpacked
there by hand are never touched. A fetch that fails removes only the clips it
wrote itself and leaves earlier clips alone, and a text-only fetch never removes
audio. Clips fetched by a tulip version before 0.1.0 are not on that list; to
clear them, delete `clips/` and fetch again.

## The manifest format

A manifest is a CSV, TSV, or JSON Lines file. The default names are
`manifest.csv`, `manifest.tsv`, and `manifest.jsonl`, probed in that order. Each
row is one sample. Every column is optional, except that each row needs at least
one of `text` or `audio_path`.

| Column | Meaning |
| --- | --- |
| `id` | Stable sample ID (synthesised from file and line when absent) |
| `text` | The transcription or written text |
| `audio_path` | Audio file path, relative to the corpus directory |
| `speaker_id` | Speaker identifier. Fill this whenever the corpus provides it. |
| `family` | Dialect family (`greater_polish`, `lesser_polish`, `masovian`, `silesian`, `kashubian`, `standard`) |
| `dialect` | Regional dialect (e.g. `podhale`, `silesia`, `kurpie`). The family is derived. |
| `region` / `village` / `voivodeship` | Finer geography |

Any other columns are kept in `Sample.metadata`. Example:

```csv
id,text,audio_path,speaker_id,dialect,village
d001,"Hej, baca się pyto, kaj się owce pasą.",clips/d001.wav,inf-07,podhale,Chochołów
d002,"Jo żech je z Katowic i godom po naszymu.",clips/d002.wav,inf-12,silesia,Katowice
```

**Speaker IDs and leakage.** Splits are speaker-disjoint. No speaker appears in
more than one of train, validation, or test. When a manifest has no `speaker_id`,
tulip synthesises a stable surrogate from the village, region, and dialect
metadata. This grouping errs toward over-grouping, which is the safe direction.
Explicit speaker IDs always beat surrogates, so record them when you can.

## Tier 1: dialect corpora with fine-grained geography

Neither corpus offers a licence or a bulk download, so getting either one starts
with written permission from its publisher. The notes below record what the two
sites say about themselves, as checked in December 2026; they are not legal
advice.

**The two overlap.** dialektarium republishes recordings taken from DGP, so they
are largely the same material and often the same speakers. Listed as two
independent corpora, they would give duplicate samples and put one informant on
both sides of a "speaker-disjoint" split under two different speaker IDs. Treat
DGP as the primary source, and either assemble one of the two or deduplicate
across them by informant and village before any split.

**Informants are identifiable.** DGP names each informant with their birth date,
birthplace, village and family details, and dialektarium gives gender, birth year
and village. Keep names out of the manifest and give each informant a pseudonymous
`speaker_id`.

### dialektarium (<https://dialektarium.pl/>)

A popular-science portal of dialect recordings with orthographic transcriptions,
run by the Instytut Różnorodności Językowej Rzeczypospolitej (IRJR), a state
cultural institution, with Halina Karaś as author of its introduction
(<https://dialektarium.pl/dialektarium/>).

- **Material.** Recordings made in 2006 to 2010 in more than 100 villages across
  the Mazovian, Lesser Polish, Greater Polish and Silesian dialects, each with a
  transcription that keeps the main phonetic features. It has no Kashubian
  section. The recordings come from DGP, supplied by the Towarzystwo Kultury
  Języka, and the site says they were shared for educational purposes.
- **Metadata per entry.** Dialect and regional gwara (from the page hierarchy),
  village, the informant's gender and birth year, the recording date, and an MP3
  (for example <https://dialektarium.pl/bronowanie/>). There is no speaker ID.
- **Terms.** No licence or terms-of-use page; every page carries only
  "© 2024 Instytut Różnorodności Językowej Rzeczypospolitej. Wszelkie prawa
  zastrzeżone" (all rights reserved). No export or API.
- **Permission contact.** IRJR, <kontakt@irjr.pl>, as listed on
  <https://dialektarium.pl/>.

```text
data/raw/dialektarium/
    manifest.csv        # text, audio_path, speaker_id, dialect, region, village
    clips/*.wav
```

### dgp: Dialekty i gwary polskie. Kompendium internetowe

<http://www.dialektologia.uw.edu.pl/>, edited by Halina Karaś and described in the
TMJP guide at
<https://przewodnik.tmjp.pl/dgp-dialekty-i-gwary-polskie-kompendium-internetowe/>.

- **Publisher.** Zakład Historii Języka Polskiego i Dialektologii of the University
  of Warsaw with the Towarzystwo Kultury Języka; the 2010 edition credits funding
  from the Minister of Culture and National Heritage. It succeeds the earlier
  "Gwary polskie. Przewodnik multimedialny" (<https://gwarypolskie.uw.edu.pl/>).
- **Material.** Roughly 390 dialect texts from more than 100 villages across the
  Mazovian, Greater Polish, Lesser Polish and Silesian dialects, plus 9 Kashubian
  texts. Almost every text has an MP3 and an orthographic transcription that keeps
  the main phonetic features. Dialect, region and village come from the page
  hierarchy, not from structured fields.
- **Terms.** The only rights statement is "© by Authors", and texts are credited to
  many named authors. No licence, terms, download or contact page.
- **Permission contact.** The responsible unit is the Zakład Historii Języka i
  Dialektologii at the Instytut Języka Polskiego UW
  (<https://ijp.uw.edu.pl/index.php/struktura/zaklad-historii-jezyka-i-dialektologii/>,
  general contact <https://ijp.uw.edu.pl/index.php/o-instytucie/kontakt/>).
- **Availability.** The site timed out when checked on 2026-12-16; archived copies
  of its pages are on the Wayback Machine.

```text
data/raw/dgp/
    manifest.csv        # text, speaker_id, dialect, region, village
```

## Tier 2: single-dialect corpora

### korpus_spiski (<https://journals.akademicka.pl/lv/article/view/727>)

Transcribed spoken Spisz dialect. Layout: `data/raw/korpus_spiski/manifest.csv`.
The loader defaults every row to `dialect=spisz`. Provide `village` and
`speaker_id` where known.

### mackowce: Elektroniczny Korpus Tekstów Gwarowych z Maćkowiec

<https://przewodnik.tmjp.pl/ektgm-elektroniczny-korpus-tekstow-gwarowych-z-mackowiec-na-podolu/>

Borderland (Podolia) dialect texts. Layout: `data/raw/mackowce/manifest.csv`.
Rows default to `dialect=podolia`.

## Tier 3: general Polish and weakly labelled speech

### nkjp: Narodowy Korpus Języka Polskiego (<https://nkjp.pl/>)

Standard-Polish negatives for dialect-vs-standard classification.
`tulip data download nkjp` streams the NKJP-1M balanced subcorpus tarball (about
163 MB, GNU GPL, from `clip.ipipan.waw.pl`). It parses the TEI `text.xml`
documents in memory and writes about 40k paragraphs to
`data/raw/nkjp/manifest.csv`. Each source document becomes one surrogate speaker,
so splits stay leakage-free. Rows are labelled `family=standard`. Manual assembly
with the same layout (a `text` column) also works.

The tarball comes over https and is checked against a pinned SHA-256 before it is
parsed, so a changed or swapped archive fails instead of quietly becoming a
different corpus. The check also applies to a mirror given as `url=`, since a true
mirror serves the same bytes. From Python, pass `sha256="<hex>"` to expect a
different archive, or `sha256=None` to skip the check on purpose.

### spokes (<https://spokes.clarin-pl.eu/>)

Conversational spoken Polish, mostly standard. Layout:
`data/raw/spokes/manifest.csv` with `text` and `speaker_id`.

### common_voice_pl (<https://commonvoice.mozilla.org/>)

This loader reads the official release layout directly. No manifest is needed:

```text
data/raw/common_voice_pl/
    validated.tsv       # or pass tsv="train.tsv" etc. in the dataset params
    clips/*.mp3
```

`tulip data download common_voice_pl` fetches `validated.tsv` (sentences plus
speaker and accent metadata, CC0) from a community mirror. By default it does not
fetch the audio clips, which run to tens of GB. Both the TSV and the audio are
read at one pinned commit of the mirror, so a later edit to it cannot change what
a download returns. From Python, pass `revision="<commit>"` to read another one.
The pinned commit belongs to the default mirror alone, so another `repo=` is read
at its own `main`, with a warning, unless you also pass its `revision=`.

Add `--audio` to also fetch the clips (needs the `hf` extra). The mirror is a
loading-script dataset, which current `datasets` releases cannot run, so tulip
fetches its plain release files instead: one split's TSV and that split's audio
shard. It extracts the clips the TSV rows name into `clips/` and writes those
rows, with all their columns, as the release TSV. The standard loader then reads
text and audio together with no extra setup. `--limit` caps the rows (picked
across speakers, so `--limit 50` gives about 50 speakers), but the shard always
downloads whole: about 0.7 GB for the Polish train split. Where a split has
several shards (other locales do), the rows are picked from the share of the
transcript the first shard holds, widening to more shards only when that share is
too small, so a limited fetch downloads no more shards than it needs. Add
`--force` if a text-only `validated.tsv` is already present:

```bash
tulip data download common_voice_pl --audio --limit 500 --force
```

For a quick check from Python, the dev split's shard is smaller (about 0.3 GB):
`DATASETS.create("common_voice_pl").download(root, audio=True, split="dev", limit=50)`.

Alternatively, download the official release from Mozilla and drop `clips/` next
to the TSV. A later `--audio` fetch into the same folder keeps those clips, and
any clip that a release TSV in the folder still names.

`client_id` becomes the speaker ID. Rows default to standard Polish.
Self-reported accent strings are kept in metadata. You can promote them to
dialect labels:

```yaml
datasets:
  - name: common_voice_pl
    params:
      accent_to_dialect:
        śląski: silesia
```

## Tier 4: ASR aggregations

### bigos (<https://huggingface.co/datasets/amu-cai/pl-asr-bigos-v2>)

Aggregated Polish ASR corpora. `tulip data download bigos` fetches the
transcriptions into `data/raw/bigos/manifest.csv`. BIGOS has no dialect labels:
its samples default to `family=standard`, like NKJP's (see
[Using unlabelled speech corpora](#using-unlabelled-speech-corpora)). The
dataset is gated: sign in on the Hub, accept the access conditions on the
dataset page, and authenticate locally (`hf auth login`, or set `HF_TOKEN`)
first.

BIGOS is published as a loading script, which current `datasets` releases cannot
run, and the Hub makes no parquet conversion of it. But the release is a set of
plain files, one folder per source corpus (a "subset"), and tulip reads those
directly: `data/<subset>/<split>.tsv` holds the transcriptions and
`data/<subset>/<split>.tar.gz` the audio. The subsets are:

```text
fair-mls-20                 pjatk-clarin_studio-15   pwr-azon_spont-20
google-fleurs-22            polyai-minds14-21        pwr-maleset-unk
mailabs-corpus_librivox-19  pwr-azon_read-20         pwr-shortwords-unk
mozilla-common_voice_15-23  pjatk-clarin_mobile-15   pwr-viu-unk
```

A mistyped `--subset` is reported with this list, read from the Hub.

Add `--audio` to also materialise the clips. They come from the release
tarballs and are recorded in the manifest's `audio_path` column. That is what
gives the neural-audio models a first-party real corpus. The full release is
about 28 GB, and `--limit` caps the rows but not the download: each subset's
tarball comes down whole. So use `--subset` to fetch only the source corpora you
want. `pwr-viu-unk` is one of the smallest (its train tarball is about 80 MB);
`pjatk-clarin_studio-15` is one of the largest (about 4.2 GB):

```bash
tulip data download bigos --audio --subset pwr-viu-unk --limit 500
```

Subsets are read in name order, and a limited fetch fills them in that order: it
picks across the speakers of the first subset, moves to the next only if the
first runs out, and never reads a subset it does not need. So a limited audio
fetch downloads no extra tarballs, and without `--subset` it takes everything
from the first subset. Three subsets (`pwr-maleset-unk`, `pwr-shortwords-unk`,
`pwr-viu-unk`) record no speaker at all, so tulip treats each as one speaker. A
fetch scoped with `--subset` keeps
the manifest rows of every other subset, so you can build the corpus up a few
subsets at a time (add `--force`, since the corpus is then already present).
This only works between fetches of the same kind: a text-only manifest and an
audio one have different columns and are never merged, so an audio fetch
replaces a text-only manifest (tulip logs a warning when it does). A fetch
without `--subset` replaces the whole manifest. A fetch that fails leaves the
manifest and clips from earlier fetches as they were.

You can also assemble `data/raw/bigos/manifest.csv` yourself, or stream
transcriptions in configs with the `hf` extra:

```yaml
datasets:
  - name: bigos
    params:
      from_hub: true
      split: train
      limit: 10000
```

## Using unlabelled speech corpora

BIGOS and Common Voice give you real Polish speech in quantity, but neither says
which dialect anyone speaks. BIGOS has no dialect field at all. Common Voice has
a free-form `accents` field that `accent_to_dialect` can map to a dialect, but
the Polish release mostly leaves it empty. So these corpora never give
dialect-level results, and a dialect-level config drops their samples. Both are
standard Polish, and their loaders label every sample `family=standard`. That
default comes from the loader, so read them through it: a config entry or
`--dataset bigos`, not a path to the manifest, which the generic reader loads
without it. What they are good for:

1. **Standard-Polish negatives.** At `target: family`, "is this dialectal at
   all?" needs examples of standard Polish, and these supply them alongside NKJP.
2. **ASR robustness.** Their human transcripts let the ASR bridge measure how
   much a standard-Polish model gets wrong (`tulip data transcribe --report`, see
   below), which is the ceiling on what the transcribed-speech track can show.
3. **Audio smoke tests.** They exercise the speech models and the audio fetch
   on real recordings before any dialect audio is in place.

For the first, `benchmarks/configs/real_family_char.yaml` pits dialektarium and
dgp against NKJP, Common Voice and BIGOS:

```bash
tulip train benchmarks/configs/real_family_char.yaml
```

Read its score with one caveat. The corpora are written differently: NKJP text
is punctuated, while BIGOS transcripts mostly are not. A character model can
pick up such formatting, so part of the score may come from telling corpora
apart rather than telling dialect from standard. Before you read the board as a
dialect result, check how the dialect corpora are written, or compare a run
with the punctuation stripped.

They are not a pool for self-training or active learning (`tulip selftrain`,
`tulip acquire`): those need dialect material that is unlabelled, and these are
already known to be standard Polish.

## The synthetic corpora: no acquisition required

Two corpora need no licence and no download, because they are generated in
memory: `synthetic` (text) and `synthetic_audio` (audio). A fresh clone can run
the whole toolkit offline.

```bash
tulip train configs/synthetic_text.yaml     # dialect level
tulip train configs/synthetic_audio.yaml    # audio parity
```

Both are test fixtures, not real speech. Their scores say nothing about real
dialect identification. For what they contain, the `marker_dropout` knob, and how
to write an auditable copy to disk, see
[Synthetic corpora](guide/synthetic-corpora.md).

## Transcribing audio to text: the ASR bridge

An audio corpus can feed the text pipeline. `tulip data transcribe` runs each
clip through Whisper and writes a manifest whose `text` is the transcript, so a
labelled speech corpus (dialektarium's audio) becomes a transcribed-speech track
that every text model trains on directly. The clips' labels and audio paths are
preserved, so the same corpus stays usable for the audio models too. BIGOS and
Common Voice work here as well, but they carry no dialect labels, so with them
the bridge checks the plumbing and measures ASR error rather than producing a
dialect track.

```bash
tulip data transcribe --dataset bigos --out data/raw/bigos-asr --limit 500
tulip data transcribe --dataset common_voice_pl --out data/raw/common_voice_pl-asr --limit 500
```

It reads a split `.jsonl`, a manifest, or a directory, or with `--dataset` a
registered corpus under `--root` (default `data/raw`). Use `--dataset` for a
layout that is not a manifest, such as a Common Voice release. The clips must be
on disk, so fetch them first (`tulip data download common_voice_pl --audio`); it
skips samples whose clip is missing and says how many. `--limit` picks across
speakers, so a small run still has many. The new manifest names each clip
relative to its own folder where it can (for example `../bigos/clips/x.wav`), so
it loads from any working directory. Transcription needs the `speech` extra
(Whisper via `transformers`). Pass `--cache <dir>` to memoise transcripts by
audio content and checkpoint, so a rerun is offline and free; `--checkpoint` and
`--language` (default `pl`) pick the model and force the decode language. The
result is an ordinary manifest, so validate and train on it like any other
corpus.

The manifest also keeps each clip's human transcript, as `reference_text`, so you
can see how faithful the ASR was. This matters for dialect work: a model trained
on standard Polish tends to write a dialect word as its nearest standard one, and
then the dialect signal is gone before any text model sees it. Add
`--report asr-report.json` to measure it:

```bash
tulip data transcribe --dataset common_voice_pl --out data/raw/common_voice_pl-asr \
  --limit 500 --report data/raw/common_voice_pl-asr/report.json
```

The report gives the word error rate (WER) and character error rate (CER) over
every clip with a reference, plus each clip's counts, so you can find where the
model struggled. Both texts are lower-cased and stripped of punctuation first,
since a transcriber and an ASR model write those differently; Polish diacritics
are kept. Totals sum the edits over the summed reference lengths, so a long clip
counts in proportion, and a clip the model left empty counts as every word
missed. Numbers are not normalised: a reference that spells out `tysiąc
dziewięćset` against a transcript's `1900` counts as errors, so expect a higher
WER on corpora whose references write numbers in words. Re-transcribing a
transcribed manifest keeps the original human reference.

## Validating a manifest

Check a manifest you assembled by hand before you trust it:

```bash
tulip data validate data/raw/<corpus>/manifest.csv
```

It reports structural errors (no `text` or `audio_path` column, malformed rows,
bad encoding), missing audio files, and whether surrogate `speaker_id`s will be
synthesised. Labels outside the taxonomy are warnings, not errors: corpus-specific
label strings are allowed to flow through. The command exits non-zero only on
errors, so it works as a CI gate.

## Building a reproducible benchmark split

```bash
tulip data prepare configs/text_baseline.yaml
```

This writes `train/validation/test.jsonl` plus `build_manifest.json` (sizes,
per-class distribution, source counts, and the exact configuration) under the
experiment's artifact directory. Two things make the result comparable across
runs. Deduplication runs before splitting, so near-duplicates cannot straddle
splits. Grouping keeps speakers disjoint. `tulip benchmark` then evaluates any
number of models against the same frozen split.

For a whole suite at once, `tulip leaderboard benchmarks/suite.yaml` regenerates
the committed leaderboard under `benchmarks/results/`. Its `leaderboard.md` and
`provenance.json` are byte-identical across re-runs for a fixed seed. See
`benchmarks/README.md`.

That committed board runs on the offline `synthetic` corpus. Its scientific
companion, `benchmarks/real_text_suite.yaml`, runs the same competitors on real
prose (`dialektarium` + `dgp`). Acquire those two corpora as above first, then:

```bash
tulip leaderboard benchmarks/real_text_suite.yaml --out artifacts/real-text
```

Its inputs are not in the repository, so CI never runs it and it makes no
byte-for-byte reproducibility claim. Once someone holding the corpora has run it,
only its digests and aggregates are committed: `leaderboard.md`,
`provenance.json`, the `significance-*` files, one split lock per config
(`split_lock-real-text-char.json`, `split_lock-real-text-lexical.json`), and the
aggregate analysis JSON under `analyses/`, all under
`benchmarks/results/real-text-leaderboard/`. That directory's README holds the
policy, and `tulip repro verify-lock` rebuilds a config's split from your local
data and checks it against the committed lock. See `benchmarks/README.md`.

That suite is the dialect-level track. For the family level, with NKJP, Common
Voice and BIGOS as standard-Polish negatives, train
`benchmarks/configs/real_family_char.yaml` once all five corpora are in place.
