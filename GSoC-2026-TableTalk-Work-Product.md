# GSoC 2026 Work Product: TableTalk

This was a good summer. I came into it expecting to build a tone classifier, and
spent most of it building the thing that tells you whether a tone classifier is
working. That turned out to be the harder half, and the more useful one. A lot of
what follows is negative results, written up the way they actually happened,
including the two occasions where the fault was in my own measurement rather than
in the model.

I spent Summer of Code 2026 working on TableTalk with HumanAI. TableTalk is a
multisensory storytelling platform for tabletop games: the idea is that sound and
lighting should follow the story instead of being cued by hand. Prof. Matt Davis,
of Theatre and Dance at the University of Alabama, leads the project and mentored
me through it. My side of the work was the modelling and the measurement.

All of the code sits in two pull requests on the project repository.
[PR #13](https://github.com/mjdavis9/tabletalk-humanai/pull/13) is the bulk of it,
23 scripts and 15 write-ups. [PR #12](https://github.com/mjdavis9/tabletalk-humanai/pull/12)
was merged earlier in the summer and carries the pipeline work that came before.

---

## Summary

TableTalk wants to drive sound and lighting from the *narrative tone* of a live
tabletop roleplaying session. My half of the summer was everything downstream of
the audio: building the measurement, running it, and finding out what it says.

The headline is a negative, and it was pre-registered as one before any ground
truth existed. An audio LLM agrees with a human expert on the tone of a scene at
**Cohen's kappa 0.197**, inside the 0.15 to 0.35 band I predicted in advance and
under the 0.3 threshold I had committed beforehand as a publishable negative.

Two measurements make that number interpretable rather than just disappointing:

- The same model, on **byte-identical input at temperature zero**, agrees with
  itself at **kappa 0.782**. That is the ceiling, not 1.0.
- Collapsing the 12-label tone vocabulary into the **5 groups that are actually
  distinguishable** moves the model from **0.197 to 0.523**, with the audio, the
  model, the prompt and the beats all unchanged. Two humans agree at **0.200**,
  no better than the model manages.

So the binding constraint is the vocabulary, not the model. That conclusion is
supported by four independent lines of evidence, described below, and it is the
main thing this project learned.

**By the numbers:** 23 scripts, 15 experiment write-ups, 4 model families tested,
1 episode segmented into 32 beats and fully annotated, 1 held-out episode, 159
episodes analysed at corpus scale, 9 of 13 experiments reproducible at zero cost.

![Agreement on the tone of 32 beats](https://raw.githubusercontent.com/vybhav72954/gsoc-2026-tabletalk/master/figures/01-agreement.png)

*Every value here should be read against the 0.782 ceiling, which is the model
against byte-identical input. The achievable range was never 0 to 1.*

---

## 1. The problem

The project needs to know when the *mood of a story* changes, so that sound and
lighting can follow it. That sounds like emotion recognition and it is not.

- **Speaker emotion** (happy, angry, sad) has public models and public datasets:
  RAVDESS, IEMOCAP, MSP-Podcast.
- **Narrative tone** (mysterious, epic, whimsical) has **neither**. No public
  model outputs it, and no public corpus labels it.

A dataset survey I ran earlier in the summer confirmed both gaps. Every emotion
corpus labels the speaker, not the scene. The only on-domain corpus for tabletop
audio, CRD3, is text only with no timestamps and no tone labels.

That leaves one route: annotate our own material against a fixed vocabulary and
measure whether a machine can recover the same judgment.

---

## 2. What I built

Five stages, all in [`ai-experiments/`](https://github.com/mjdavis9/tabletalk-humanai/tree/feat/modelling-pipeline/ai-experiments).

```
audio + chapters
    |
    +-- 1. segment          build_beat_scaffold.py, build_beat_sheet.py, sync_beat_sheet.py
    +-- 2. isolate the DM   diarize_dm.py, dm_export_audit.py
    +-- 3. tag              clap_tag_beats.py, gemini_tag_beats.py,
    |                       ser_arousal_pass.py, beat_text_markers.py
    +-- 4. human labels     build_tone_annotation.py, build_audio_only_kit.py,
    |                       build_tone_questionnaire.py
    +-- 5. compare          compare_tone_labels.py, run_prereg_comparisons.py
```

**Test bed.** Critical Role Campaign 2 Episode 1, three hours 24 minutes,
rights-cleared for use. Segmented into **32 dramatic beats** covering **2 hours
27 minutes** of labelled audio. Episode 3 (3 hours 59 minutes) held out untouched
for replication.

Beats were cut on shifts in **intention and action**, never on tone. Cutting on
tone would pre-sort the audio by the exact thing being measured.

**One vocabulary source.** `tone_prompts.py` generates the annotation
spreadsheet, its dropdown, and every model prompt. Human and machine labels are
therefore scored against literally the same object, which is what makes them
comparable at all.

---

## 3. Isolating the Dungeon Master

The project lead's thesis is that atmosphere is authored by the DM rather than by
the whole table. In a tabletop RPG the DM narrates the scene, voices NPCs and
controls pacing, while players react. If that holds, the product should listen
mostly to the DM.

Testing it needed DM-only audio, which did not exist. Critical Role does not
release isolated microphone stems, so I diarized a 3.5-hour, 9-speaker mix.

**Pipeline:** ffmpeg to 16 kHz, 1.5-second windows at 0.75-second hop, energy
gate, `microsoft/wavlm-base-plus-sv` x-vectors, over-cluster then merge centroids,
largest cluster is the DM. **11,690 embeddings** became **1,051 DM speech
regions** and **1 hour 23 minutes** of DM-only audio.

Deliberately **zero new dependencies and no gated models**: `transformers`
already ships the speaker model, which avoids a terms-acceptance step and keeps
the whole thing reproducible by anyone.

**Validation, three independent ways:**

| check | result |
|---|---|
| Cluster size vs transcript word share | **56.7% vs 52.7%**, and the pipeline never reads the transcript |
| Full cluster profile vs cast | 49.7 / 12.5 / 11.8 / 9.8 / 9.2 / 3.5 / 2.6% against 52.7 / 11.1 / 8.5 / 7.9 / 7.6 / 5.8 / 3.9 / 2.5% |
| Held-out episode, no re-tuning | **51.3%** against a **46.4%** bar (next speaker 11.1%, ratio 4.2x) |

The error **flips sign** between episodes, 3 points cold on one and 5 points hot
on the other, so the honest accuracy is **plus or minus 5 points, not 3**.

**Known limit:** the merge left 7 clusters for 8 cast members, so some
DM-assigned audio is probably not the DM. There is no reference diarization, so
precision and recall are unmeasured.

![Speaker isolation validated against transcript word share](https://raw.githubusercontent.com/vybhav72954/gsoc-2026-tabletalk/master/figures/02-diarization.png)

---

## 4. Four model families

### CLAP zero-shot: a clean negative

`laion/larger_clap_general`, scoring beat audio against the tone words.

It used **2 of 12 labels**. `11 Out-of-Character` took **27 of 32 beats (84%)**,
a label explicitly flagged as one an audio-only model structurally cannot judge.
Mean argmax margin **0.031**, with 9 of 32 beats decided by less than 0.01.

I then re-derived the argmax with the top label removed, then the next:

| removed | new top label | share |
|---|---|---:|
| nothing | 11 Out-of-Character | 27/32 (84%) |
| 11 | 04 Funny/Goofy | 26/32 (81%) |
| 11, 04 | 05 Joyful/Whimsical | 26/32 (81%) |
| 11, 04, 09 | 05 Joyful/Whimsical | 28/32 (88%) |

**The pile migrates intact.** This is not a prompt-wording problem, so no amount
of prompt tuning would have fixed it. Re-running on DM-only audio reproduced the
collapse almost exactly (2 of 12 labels, 72% on one, margin 0.0347), which
falsifies it on a second independent input.

Against ground truth it scores **kappa −0.023**, below chance.

### Gemini audio LLM: works, but fragile

`gemini-3.6-flash` over the same 32 beats. Uses 7 of 12 labels, no content
blocks, and produces a plausible tonal arc. This is the working tagger.

But its stability is poor in a way that took three runs to see:

| comparison | agreement | kappa |
|---|---:|---:|
| **mixed audio vs itself, byte-identical input, temperature 0** | **84.4%** | **0.782** |
| mixed vs DM concatenated | 78.1% | 0.699 |
| mixed vs DM timeline-preserved | 78.1% | 0.691 |
| DM concatenated vs DM timeline-preserved | 78.1% | 0.704 |

Removing seven speakers moves kappa by 0.083. **The model disagrees with itself
by 0.218.** So roughly 72% of the mixed-vs-DM difference is resampling noise, and
`temperature=0` is not deterministic here.

It is also the same beats, not just the same magnitude. The repeat run flips
beats 4, 8, 11, 13 and 17; my pre-registered mixed-vs-DM disagreement list was 1,
4, 8, 11, 13, 16, 17. Five of seven overlap, against an expected overlap of 1.09
under the null (hypergeometric **p = 1.0e-4**).

**Self-reported confidence is worthless.** 127 of 128 tags across four runs came
back `high`, including every label that moved under manipulations that should not
have mattered.

### Dimensional SER: alive, heavily confounded

`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, outputting arousal,
valence and dominance continuously rather than picking a label. Attractive
because a lighting cue wants a *level*, not a label.

Pre-registered before running, with the combat block defined by the segmentation
titles, which predate every tone label, so the contrast is not circular.

- **Not degenerate:** F = 17.2 across beats (p < 0.0001), beat means spanning
  0.452 to 0.749. Compare CLAP's 2 labels and 0.031 margin.
- **But 59% loudness:** correlation with window RMS is **+0.768**.
- **A level meter does the job as well:** combat separation p = 0.056 for plain
  loudness against p = 0.053 for the model. As a combat detector it does not
  earn its download.
- **Arousal is not beat-aligned; valence is.** Circular-shift null: arousal
  p = 0.75 / 0.87 / 0.78 across three audio exports, valence
  p = 0.0003 / 0.007 / 0.046.

That last row was not predicted and is the most interesting open thread in the
project.

### Per-beat text markers: alive and free

Counting scene-setting marker families per beat over the ASR transcript. Only
possible because the speech-to-text pass produced the first timestamped
transcript of the episode.

- Non-degenerate: `SPATIAL` F = 3.20 (p = 0.0008), `SENSORY_AV` F = 7.30
  (p < 0.0001), while raw wordiness does not vary across beats (p = 0.218).
- The combat hypothesis is a **clean pre-registered negative**: gap +0.097,
  corrected **p = 0.325**, and its own word-count baseline separates combat
  better than any marker family (p = 0.126 against 0.194). Combat segments are
  simply wordier, 37 words against 27.
- Beat alignment is suggestive but does **not** survive correction: 3 of 4
  families clear 0.05 uncorrected, min-p across families gives **p = 0.067**.

**Product finding:** the atmospheric vocabulary is in the *approach*, not the
fight. `SENSORY_AV` is **lower** during combat and concentrates in the
pre-combat scene-setting beats. For a system driving sound and lighting, the
cue-rich material is the build-up.

### Which signals track the beat boundaries

Four signals, one question: do the dramatic boundaries a human drew show up in
the data at all?

![Beat boundary alignment across four signals](https://raw.githubusercontent.com/vybhav72954/gsoc-2026-tabletalk/master/figures/03-beat-alignment.png)

Three say no. Acoustic valence says yes, and that was not predicted. Two
unrelated signals independently agreeing that the boundaries are not acoustically
marked is a result in itself: the dramatic judgment is irreducibly human, which is
an argument for a tool that assists rather than replaces.

---

## 5. The DM authorship thesis, tested on text

Every test above routes through an audio model, which means model-versus-model
with no ground truth. So I tested the *thesis* instead of the tagger, by counting
marker families in the CRD3 transcript. No model, no audio, no API spend.

The claim has to beat **volume**, not zero. The DM holds 52.7% of the episode's
words, so "most tone language is his" is trivially true. The question is whether
his share of scene-setting language **exceeds his share of words**.

Four pre-registered marker families, structural rather than tonal (grammatical
narration constructions and concrete audiovisual vocabulary, because picking mood
words would beg the question):

| family | C2E1 (bar 52.7%) | C2E3 (bar 46.4%) |
|---|---:|---:|
| PERCEPTION ("you see", "as you enter") | **88.8%** (+36.0, p<0.0001) | **89.5%** (+43.1, p<0.0001) |
| SPATIAL ("in front of you", "the room") | **81.8%** (+29.0, p<0.0001) | 60.5% (+14.1, p=0.012) |
| SENSORY_AV (light, dark, silence, echo) | **76.6%** (+23.8, p=0.0036) | 59.8% (+13.3, p=0.018) |
| **AFFECT_1P (control)** | **14.6%** (−38.2, p<0.0001) | **16.5%** (−29.9, p<0.0001) |

The control family is what makes this falsifiable. If the DM simply dominated all
language, first-person affect would go the same way as the other three and the
result would be volume re-measured. It goes hard the other way. This is a
**division of labour**: the DM authors the scene, the players author the affect.

### Scaled to all 159 CRD3 episodes

The single-episode script already took a `--transcript` argument, so the full
corpus was a download loop plus an aggregation pass. About 4 minutes, zero spend.

| family | direction holds | median lift over word share |
|---|---:|---:|
| PERCEPTION | **159/159** | **+42.7 points** |
| SPATIAL | **159/159** | +21.5 |
| SENSORY_AV | 155/159 | +15.9 |
| **AFFECT_1P (control)** | **159/159** | **−32.6** |

All four directions hold together in 155 of 159 (sign test p = 3.6e-41), and the
max-statistic test clears 0.05 in **159 of 159**. DM word share ranges 33.7% to
63.7% across episodes, so each is scored against its own bar.

### Lighting is not sound

Splitting the audiovisual family into the two channels TableTalk actually drives,
tested paired within episode:

- Visual lift beats audio lift in **144 of 159** episodes (sign p = 6.2e-28,
  Wilcoxon p = 6.1e-25, median paired difference **+27.0 points**).
- Median visual lift **+28.7** (significant in 133/159) against median audio lift
  **+5.0** (significant in only **21/159**).
- In Campaign 2 the median audio lift is **negative (−2.4)**: the DM's
  sound-vocabulary share sits *below* what pure volume predicts.

**A DM-only microphone is a strong signal for lighting cues and adds little for
sound cues.** That is a design decision the project can make now.

**Limits that travel with this:** the transcript is abridged; lexical markers are
proxies for narration; and 159 episodes of one DM is still **n = 1 on the variable
that generalises**. Scaling fixed the sample-size objection and nothing else.

---

## 6. The result

The project lead annotated all 32 beats from full video and full context, against
the same 12-label vocabulary. That is the measuring stick.

**Quality control before any number:** 32 of 32 beats labelled, spans
byte-identical to the locked beats file, all labels valid, the harness joins
without abort. He used **9 of 12 labels**, with no block bigger than 7.

| comparison | agreement | kappa | tier |
|---|---:|---:|---|
| **Human vs human** | 28.1% | **0.200** | reliability |
| **Model (mixed audio) vs human** | 28.1% | **0.197** | **headline** |
| Model (DM concatenated) vs human | 34.4% | 0.274 | secondary |
| Model (DM timeline) vs human | 28.1% | 0.201 | secondary |
| CLAP (mixed / DM) vs human | 3.1% | −0.023 / −0.014 | secondary |

**Read every one of these against the 0.782 ceiling, not 1.0.** The achievable
range was 0 to 0.782, and 0.197 is 25% of it.

**One caveat that has to travel with the human-vs-human number.** The second
annotator was me, and I had already seen all five machine label sets before
labelling. My labels are therefore not independent of the models, and the
contamination pushes in a known direction, toward them. So 0.200 is a *degraded*
reliability check, not a clean one, and on its own it cannot separate "the
vocabulary is hard" from "contamination re-measured". I committed my labels
before the expert's arrived so the timestamps show nothing was adjusted after the
fact, but that fixes post-hoc adjustment, not prior exposure.

The finding below does not depend on that number, which is why it carries the
argument instead.

### The decisive finding

Collapse the 12 labels into the 5 groups a separate analysis had already shown
are not distinguishable, and:

- Model vs human: **kappa 0.197 to 0.523**, agreement **28.1% to 68.8%**
- Human vs human: **0.200 to 0.348**

Nothing about the audio, the model, the prompt or the beats changed. Only labels
that were already shown to be indistinct were merged.

**The model is not failing to hear the scene. It is failing to choose between
labels that are not distinct.**

![12 labels collapse into 5 measurable groups](https://raw.githubusercontent.com/vybhav72954/gsoc-2026-tabletalk/master/figures/04-label-collapse.png)

Corroborating this from three directions that never touch each other:

- **57%** of model-versus-human disagreements sit *inside a single group*.
- **12 of the 13 combat beats** the human labelled fall inside one group
  (a second annotator: 11 of 13).
- The `10 Combat` label was used on **2 of 13 fight beats by the expert**, 3 by a
  second annotator, and **13 of 13 by the model**. A label added specifically
  because the episode needed it, and humans reach for it under a quarter of the
  time, because inside a fight the *tone* keeps moving while "Combat" describes
  the *situation*.

### The pre-registration earned its keep

DM-concatenated audio scored 0.274 against the headline's 0.197, which reads as
"narrowing to the DM improves agreement by 39%". The timeline-preserved export of
**the same DM audio** scored 0.201. One export only means an export effect, not a
DM effect, and the +0.077 gain is a third of the 0.218 noise floor.

Without the both-exports rule committed while the annotation sheet was still
blank, that number would have been published as a real improvement.

### Human confidence is informative where model confidence is not

| | high | medium | low |
|---|---:|---:|---:|
| Expert annotator | 5 | 11 | **15** |
| Second annotator | 16 | 8 | 8 |
| Model | **127** | 0 | 1 |

The domain expert, working from full video with the codebook open, is the least
confident party in the project and rates himself low on **47% of beats**. That is
the vocabulary, not the annotator.

---

## 7. Why the vocabulary is the constraint

A separate analysis asked the prior question every post-mortem had skipped: **are
these 12 tones distinguishable as concepts at all?** Free, no audio, seconds to
run.

Several label pairs sit **closer to each other than a label sits to itself**:
Mysterious~Scary +0.895, Sorrowful~Bittersweet +0.881, Neutral~Calm +0.873,
against a within-label mean of +0.649. This is not uniform collapse, since the
furthest pair is +0.304. It is specifically **the distinctions the vocabulary
draws** that are not there.

The 12 labels **collapse into 5 groups**, and those groups then explain three
results obtained independently:

- The Funny/Joyful group is exactly the boundary a temperature-zero model cannot
  reproduce itself on (3 of its 5 self-flips).
- The Mysterious/Scary/Epic/Combat group is exactly where the human annotators
  moved around.
- On real audio, **PC1 explains 66.3%** of variance and the **effective rank is
  2.03**. The project had been reading a 12-way categorical variable off a signal
  carrying about two continuous ones. Two dimensions is what an arousal-by-valence
  model outputs.

---

## 8. What I got wrong, and caught

The most useful output of this project is a list of tests that looked rigorous
while quietly answering an easier question.

**A permutation null that was 28 points too low.** The DM authorship claim needed
to beat *volume*, so the null had to hold volume fixed. Shuffling turn labels
felt like the obvious null, but the DM's turns average 34.5 words against the
players' 10.0, so 397 random turns hold only 24.4% of words. The null centred at
0.244 instead of his 52.7% word share, and every family cleared it on volume
alone. Fixed by drawing turns until the word count matches. **It cut both ways**,
weakening one family and strengthening the control, which is the sign it is the
right null.

**A best-of-N search with a single-feature null.** Thirty-six feature-and-window
combinations reached AUC 0.719 for predicting beat boundaries from speaker
change. Against a single null that looks like a finding. Permuting the *whole
search* puts the null median at 0.199 against an observed 0.219: **p = 0.334**.

**A single test that bundled two questions.** The SER pass printed "no resolving
power, same verdict as CLAP" for a signal with F = 17 and a third-of-scale
dynamic range. The verdict was flatly wrong because non-degeneracy and
beat-alignment had been collapsed into one statistic. Splitting them reversed the
conclusion.

**A rate measured between units, blind to what happened inside them.** Speaker
churn from caption boundaries gave 2.4 changes per minute. From the diarization
directly it is **32.1 turns per minute**, 13 times higher, because 27% of
captions are longer than 7 seconds and every turn inside one was invisible. The
first number looked plausible and produced a wrong recommendation that survived
until the quantity was derived a second way.

**A metric that was measuring my own writing.** The codebook separability score
turned out to track the **lexical anchor rate**, how often a prompt repeats a word
from its own label, monotonically across four prompt sets. Mechanically appending
", a <label> moment" to every prompt, adding zero information, moved the score by
more than the entire difference between the two vocabularies being compared. The
fix was to re-author the prompts from scratch deliberately against the result and
keep only what survived: pair geometry replicates across two disjoint wordings at
**rho = +0.581, p = 2.8e-05**, so the pairs stand even though the headline number
does not.

**Not measuring the instrument first.** Three kappa values around 0.70 sat in my
notes being read as results, against a noise floor nobody had measured. The floor
turned out to be 0.782. The cost of finding out was one extra run of a script
that already existed.

The general rule these produced: **before comparing A to B, compare A to A**, and
**run the cheap baseline the model is supposed to beat in the same pass**. A
baseline found later invalidates a published claim; found in the same run it is
just a caveat.

---

## 9. Accessibility: the second track

Speaker-attributed live captions for deaf and hard-of-hearing players. Free, on
local hardware, with no new dependency: Whisper rides the `transformers` already
present, and the diarization reuses the cached x-vectors from the DM work with
all seven clusters kept instead of one. **867 captions, 24,831 words.**

Three findings that decide whether this is viable:

**Latency is a repetition problem, not a speed problem.** Uncapped, the model
runs at real-time factor **1.75**, which makes live captioning impossible. Two
generation flags take it to **0.44** for the cost of 2 lost words in 173. The
mechanism is Whisper degenerating into loops on overlapping speech and burning
its token budget, triggered by the property that *defines* tabletop audio.

**ASR caption boundaries carry no speaker information.** Conflict 57.9% against a
same-duration **random-span floor of 56.4%**. Cutting the audio at arbitrary
points does just as well. Reported bare, 57.9% reads as a model-quality problem;
the floor is what makes it structural. The consequence is architectural:
**diarize first, then transcribe**, not the other way round.

**No readable caption length avoids it.** Sliding a window over the diarization
gives the floor any segmentation of that length must pay: 2s → 59.8%, 3s →
79.1%, 5s → 88.1%, 10s → 97.3%. The median speaking turn is **1.5 seconds**. So
speaker-attributed captions are **not achievable from mixed audio at readable
lengths**, and this is the strongest argument in the project for asking for
isolated per-speaker microphone feeds, which would make every caption
single-speaker by construction.

---

## 10. Current state and what is left

**Merged:** the beat scaffold pipeline, the first CLAP pass, and the tone
vocabulary ([PR #12](https://github.com/mjdavis9/tabletalk-humanai/pull/12)).

**Open for review:** everything else, 31 commits in
[PR #13](https://github.com/mjdavis9/tabletalk-humanai/pull/13).

**Open work, in priority order:**

1. **The audio-only human ceiling control is built but unrun.** Every negative
   above is ambiguous between "our models are weak" and "the audio channel is
   thin", and nothing in the project separates those two. It would also give the
   first *uncontaminated* human-vs-human number, which is the gap in the 0.200
   noted above. A human given only the
   beat audio yields the ceiling any audio-only tagger can fairly be held to. The
   kit is in the PR, split across three listeners so it is a favour someone will
   actually say yes to. If a naive listener lands within 0.10 of the model, the
   model is at the human ceiling and the tone track has a measured answer instead
   of a run of negatives.
2. **A revised vocabulary, then re-annotation.** The 0.523 figure is a rescoring
   of existing labels. It localises the problem; it is not a forecast. Testing a
   revised scheme properly means annotating against it.
3. **Replication on the held-out episode.** Scaffolded and ready. Must be
   annotated *before* any tagger runs on it, or the human pass is contaminated.
4. **Isolated per-speaker audio.** Serves both tracks and is the only thing that
   fixes the captioning result outright.

---

## 11. Reproducing this

Everything runs from `ai-experiments/`. Nine of the thirteen experiments cost
nothing: local models, cached embeddings, or text only. Only the audio-LLM tagger
needs an API key.

```bash
pip install -r requirements.txt
cp .env.example .env          # only for the audio-LLM tagger
cd ai-experiments/scripts
```

[`ai-experiments/README.md`](https://github.com/mjdavis9/tabletalk-humanai/blob/feat/modelling-pipeline/ai-experiments/README.md)
has the quickstart, the pipeline in order, every script with its cost marked, and
an index of all 15 findings.

**Not in the repository, by design:** no audio, no transcripts, no annotation
spreadsheets, no model output. The source material is licensed for use and not
redistribution, so everything derived from it stays local. The scripts read from a
gitignored `data/` directory and say what they expect if it is missing.

---

## 12. Write-ups

One per experiment, including the ones that failed, in
[`ai-experiments/notebooks/`](https://github.com/mjdavis9/tabletalk-humanai/tree/feat/modelling-pipeline/ai-experiments/notebooks).

| write-up | subject |
|---|---|
| `matt_comparison_result.md` | **The headline result** |
| `codebook_geometry.md` | Whether the tone labels are distinguishable at all |
| `codebook_geometry_v2.md` | The revised vocabulary, and a fault found in my own metric |
| `gemini_self_consistency.md` | The instrument's noise floor |
| `prereg_matt_comparison.md` | Predictions committed before ground truth existed |
| `dm_isolation_32beats.md` | Building and validating the DM audio |
| `dm_export_confounds.md` | Sizing the export artifacts |
| `dm_authorship_transcript.md` | The thesis tested on text |
| `dm_authorship_corpus.md` | The same test across 159 episodes |
| `ser_intensity_32beats.md` | Dimensional emotion and its loudness confound |
| `beat_text_markers.md` | The free text-only tagger |
| `stt_captions_32beats.md` | Speech-to-text and speaker attribution |
| `beat_boundary_signal.md` | Whether beat boundaries are acoustically marked |
| `tone_tagger_baseline_32beats.md` | The first two taggers |
| `audio_only_ceiling_prereg.md` | Predictions for the control that is still unrun |

---

## 13. Acknowledgements

Thanks to **Prof. Matt Davis** for the project, for the domain expertise, and for
annotating 32 beats by hand so that there was something to measure against. To
**Megan**, for the tone vocabulary, and for taking the redundancy findings as a
design problem rather than as a complaint. And to **Prof. Mark Barry**, for the support
across the whole of Summer of Code.

The single most valuable thing I was given was a lab culture that treats a
documented negative as a result. Most of what is above is a negative, and the
project is better informed for it than it would have been by a number that
flattered the model.
