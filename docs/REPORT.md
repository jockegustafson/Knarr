# Knarr: where creak occurs, and what the lungs have to do with it

Technical report, KTH Speech, Music and Hearing, 2026-11-22, section 7 added 2026-11-26, 7.1–7.3 the same day (Knarr 1.4.1); 7.4 and
sections 8–10 added 2026-11-29 (`knarr --relative`); section 11 (the evaluation sample and Round 9 labelled, Knarr r, the default model
of Knarr 1.5.0, and an erratum for the Buckeye bench) added 2026-12-02. Joakim Gustafson.

## Abstract

Creak at phrase ends is often explained by falling subglottal pressure: the lungs run low, the voice drops below its phonation threshold
and turns irregular. We test this on Swedish conversation at scale with two models that never hear the word's own voice. The first predicts
Knarr's creak decisions on 2.1 million words of 34 corpora from prosody, position and an estimated lung state; the second tracks a hidden
lung volume over 330 hours of speech from detected breaths, the air cost of speech and an air balance. Where a word sits in the phrase and
how the speech leads into it predict creak (AUC 0.78 against Knarr, held-out speakers); the lung state adds almost nothing, and across
352,000 stretches of speech the inferred lung volume does not predict creak at their ends beyond position (AUC 0.602 with and without it).
Combining the context model with Knarr does not raise Knarr's test-set AUC (0.881). The context model ships with Knarr 1.4.0 as a second
view for choosing words to label: `knarr-inspect --pick disagree` picks the words where it and Knarr disagree, as in the lab's round 4.

## 1. Background

The creak tuner of the formant_tracker project (`synth/phonation/pressure_map.py`) turns a "pressure" knob into creak: a per-frame
propensity from the talker's own prosody (F0 and energy below the talker's median, closeness to a run end, falling contours, local
irregularity) is thresholded, and the threshold falls with the knob, so creak spreads from phrase ends to the whole utterance. Its stage-2
weights were fitted on Buckeye and five other corpora with CreaPy frame labels (CreaPy ≥ 0.5 as creak; logistic regression; held-out
talkers AUC 0.70 context-only, 0.72 with irregularity), at general, style, corpus, affect and speaker level. Knarr is a better creak
detector than CreaPy on Swedish conversation (test AUC 0.88 against 0.66), and the lab now has a breath detector (Kipp) that finds the
in-breaths a lung model needs. This report retrains the propensity model with Knarr labels on Swedish speech, adds a lung state, and asks
whether either helps Knarr.

## 2. The context model (lung model v2)

**Data.** 34 Swedish corpora with Knarr v2 word scores (face-to-face and remote dialogue, radio interviews and panel shows, podcasts, a
parliament set): up to 4,000 utterances per corpus and 300 per speaker, 1–15 s, ≥ 3 words; 2,100,910 words, 3,873 persons, Knarr ≥ 0.5 on
17.6 %. Never used: the speakers held out for the Swedish creak test set (and every Spontal person with such a channel), the F4N2 project's
reserved test channels and the people on them, and any utterance holding a test-set word. Per utterance (own channel, 16 kHz, ± 0.3 s):
REAPER F0 (25–500 Hz, 10 ms), 25 ms frame energy, REAPER cycle jitter.

**Features per word**, talker-relative (the speaker's medians over all their sampled utterances):

- *own voice*: median, 10th percentile and last-50-ms F0 in semitones, energy, their slopes, voiced share, the original model's end proximity;
- *lead-up*: the same F0 / energy measures over the 0.5 s before the word, and its voiced share;
- *position*: seconds and words to the utterance end, last word, pauses before and after, duration (absolute and re the speaker), letters,
  filler, speech rate;
- *lung state* (from the breath detector's tables): air spent since the last in-breath or turn gap, the breath group's total air, air left,
  share used, time since the breath, the last breath's length and a volume estimate from it;
- *local*: REAPER jitter.

**Views.** *orig*: the original four features (logistic). *prior*: lead-up, position and lung state only, nothing of the word's own voice.
*ctx*: own-voice prosody and position; *ctx_lung*: + lung state; *full*: + jitter (boosted trees for all but orig). Five folds by person.

| View | AUC vs Knarr (held-out speakers) | Swedish test set | Round 1 | Round 3 |
| --- | --- | --- | --- | --- |
| Knarr v2 itself | – | 0.881 | 0.971 | 0.606 |
| orig (the tuner's features) | 0.796 | 0.754 | 0.590 | 0.535 |
| prior (lead-up, position, lung) | 0.779 | 0.652 | 0.658 | 0.448 |
| ctx | 0.883 | 0.788 | 0.658 | 0.507 |
| ctx_lung | 0.884 | 0.783 | 0.656 | 0.525 |
| full | 0.906 | 0.772 | 0.670 | 0.569 |

Rounds 1 and 3 were sampled where detectors disagree or are unsure, so every model is weaker there. In *ctx*, one feature carries most of
the signal: the word's lowest F0 (permutation importance 0.17 AUC), which is half a creak detector, since REAPER's F0 collapses in creak.
That is why *prior* excludes the word's own voice: it is the view that is independent of Knarr. Its strongest features are the F0 of the
lead-up (0.073) and whether it falls (0.035), the pause after the word (0.039) and the word's length (0.024); the lung variables follow at
0.0002–0.011 each (time since the breath highest).

**Levels.** As in the original, the general model can be recalibrated per corpus and per speaker (a + b × logit, ridge towards the general
model; groups ≥ 400 words and ≥ 20 creaks; 5-fold CV over utterances inside the group). Speakers differ a great deal in how much they creak:
per-speaker recalibration lowers the log loss from 0.287 to 0.241 and helps 98 % of 279 speakers; per corpus only 0.299 to 0.290.

**Combined with Knarr.** A logistic regression on Knarr's logit and the view's logit, fitted on rounds 1 + 3 and scored on the test set:
prior 0.874, ctx 0.879, ctx_lung 0.880, full 0.879, against Knarr alone 0.881. No gain. (The test set was scored for this report but nothing
was chosen on it.)

## 3. The lung state (lung model v3)

The breath tables behind section 2 were built for speech synthesis from the TTS manifest, which drops a speaker's unusable words (overlap,
laughter, a cap on host speech), and for single-channel mixes the breath detector had only checked pauses inside one manifest segment; podcasts
and radio programmes showed 6–10 detected breaths per minute of speech against 19 in Spontal. Version 3 rebuilds them from complete
own-word timelines: every word the speaker said, usable or not, and every own pause through the detector.

**Data.** 30 corpora of spontaneous Swedish conversation (dialogue, interviews, panel shows, podcasts, a quiz game; read and scripted speech
left out), per corpus up to 12 hours of a speaker's own speech, files ranked by their speech in long same-speaker stretches (≥ 20 s with no
own pause > 3 s and no more than 1 s of other speech in a pause), at most 1.5 h per speaker; ~330 hours. Breath rates rose to 11–16 per
minute in podcasts and radio. The breath detector is Kipp's (WavLM-large layers 6, 8 and 10 + a BiGRU; precision 0.87, recall 0.88);
batched with an attention mask it gives the same breaths as one clip at a time (471 of 471 on a check set).

**Air balance.** Over K consecutive breath cycles of one speaker the air breathed in must match the air spent, so the breath volume model
`log V = log s_speaker + a log t + c level + spectrum terms` is fitted on within-speaker deviations of log Σ V − log S over windows of K
breaths (S = the speech's air cost: voiced phone time + w × voiceless time, × 10^(k dB / 10)). Held-out speakers, within-speaker r:

| Breath measures | K = 1 | K = 3 | K = 5 | K = 8 |
| --- | --- | --- | --- | --- |
| length | 0.16 | 0.32 | 0.35 | 0.35 |
| length + level | 0.16 | 0.34 | 0.39 | 0.41 |
| length + level + spectrum | 0.17 | 0.38 | 0.43 | 0.45 |
| all (+ level re the pause's noise floor, disfluent) | 0.17 | 0.40 | 0.46 | 0.48 |

Best air cost w = 3, k = 0.1 per dB. V grows as t^0.54 (longer breaths are slower), 10 dB louder at the same length brings ~18 % more
air, disfluent breaths ~27 % of an ordinary one. Per corpus r is 0.42–0.58 except four podcast-like sets (0.31 and below), which
suggests editing or difficult mixes.

**Hidden lung volume.** A discrete state-space model per speaker file (forward–backward over 81 volume steps, in units of the speaker's
median breath-cycle air): speech drains, detected breaths refill by the balance model, a pause without a detected breath refills with a
learned probability that grows with its length (a silent or missed breath), a long pause relaxes the volume towards rest, and going below
the floor is penalised. Optionally, creak at the end of a stretch is evidence of a low volume (P = sigmoid(α − β V)). EM on training speakers,
5 folds. With a quarter of the detected breaths hidden, the model finds them at AUC 0.665 (pause length alone 0.615), but not their size.

**Does the lung state predict creak?** At the ends of 352,070 stretches of speech (43 % with Knarr ≥ 0.5), logistic regression, 5 folds by
speaker, the state taken without that stretch's own creak evidence:

| Features | AUC |
| --- | --- |
| stretch length, pause after, words | 0.602 |
| lung state (volume, P(low)) | 0.532 (0.562 when creak elsewhere informs the state) |
| both | 0.602 |

**Checked against respiration belts (2026-11-25).** BinD (Science Tokyo Multimodal Dialogue Corpus with Respiration Signals; Funakoshi 2025, NII IDR, doi 10.32130/rdata.11.1): 72 Japanese speakers in 36 pairs with elastic chest and abdominal belts. Measured breathing does not change the creak result: with the silent-refill
probability fixed at the belt-measured curve (0.17 / 0.44 / 0.75 at 0.5 / 1 / 2 s quiet pauses, against the EM estimate's 0.35 / 0.50 /
0.65), the lung state alone gives AUC 0.576 (was 0.562) and with the stretch features 0.605 (0.602). The detector behind the lung state
hears only about a quarter of the inhalations in pauses with table microphones (precision 0.87), which limits any lung-state model built
on audio alone; see the Kipp report, section 3.4.

## 4. Rounds 3 and 4

**Round 3** (2026-11-21): 190 words sampled by Tvek's uncertainty (utterance ends of uncertain and certain utterances, fillers, medial and
random words, 15 hidden repeats) from dialogue, a three-party quiz game and podcasts. 58 creak, 127 modal, 5 unsure; repeats 15/15 the same.
Creak rates: fillers in uncertain utterances 51 %, ends of uncertain utterances 33 %, ends of certain ones 28 %, medial 28 %, random 4 %.
Tvek's p(uncertain) does not predict creak at utterance ends (AUC 0.49). Knarr reaches only 0.61 on these hard words. Training Knarr further
on the 145 usable words (ablation w) gave test 0.889 / pool-weighted 0.874 against v2's 0.881 / 0.881: within noise, not adopted.

**Round 4** (2026-11-22): 155 words from the out-of-fold predictions of section 2's *prior* view: 50 "unexpected" (Knarr ≥ 0.7, context in
its corpus's lowest 20 %), 50 "missed" (context in the top 10 %, Knarr ≤ 0.15), 30 Knarr-unsure (0.35–0.65), 15 random and 10 hidden
repeats; at most 3 per person and 1 per utterance; never within 1 s of a test-set or earlier round word. Labelled on the inspection page
(waveform with glottal pulses, spectrogram, pitch, period per cycle, half-speed playback, creaky stretches marked). Its labels go into the
next Knarr; `knarr-inspect --pick disagree` applies the same selection to any recording with the shipped context model.

## 5. The shipped context model

`knarr/weights/context_v1.json`: a one-hidden-layer net (32 ReLU units) on the *prior* features without the lung state (lead-up F0, energy,
slopes and voiced share; position; pauses; letters; filler; rate; a flag for no lead-up), trained on Knarr ≥ 0.5 for 800,000 of the words of
section 2. Held-out speakers: AUC 0.764 against Knarr; against labels 0.685 (test), 0.657 (round 1), 0.469 (round 3). `knarr/context.py`
recomputes the features from audio and word times (utterances = words split at pauses ≥ 1 s; speaker medians over the file). On 914 words its
scores correlate 0.90 with those from the training features, the difference coming from the speaker medians (one file instead of all the
speaker's sampled utterances).

## 6. Conclusions and limitations

- Where creak occurs in Swedish conversation is predicted by the prosody leading into a word and its place in the phrase, and much more by
  who is speaking. A lung state estimated from audible breaths and speech does not add to that. Either phrase-final creak is a prosodic habit
  rather than a pressure limit, or the audio-based lung estimate is too coarse to show it: the volume model explains under half of the
  variance of the air balance, and silent breaths are only partly recovered. A corpus with respiration-belt signals would settle this.
- The context model is a sampling tool, not a detector; its value for Knarr comes through labels on the words it disagrees with.
- All results are on Swedish; the corpora are broadcast and conversational, with uneven audio.

## 7. English: creak in emotional, podcast and read speech

Knarr was trained on Swedish (plus F4N2's mixed labels). To see where it stands on English, and to get English words worth labelling,
we scored 63,178 aligned words with Knarr v2 and F4N2 (2026-11-25).

**Data** (seed 7). ESD English speakers 0011–0020, acted Angry / Happy / Neutral / Sad / Surprise, 40 utterances per speaker and emotion
(2,000); MSP-Podcast, 3,000 transcribed segments of natural podcast speech chosen for emotional content; MAGES read sentences, the 14
speakers whose audio is present, 181 utterances. Words: Montreal Forced Aligner 3 with `english_us_arpa` (acoustic model and dictionary;
`--beam 100 --retry_beam 400`). Knarr v2 without the voicing gate (as trained), F4N2 gated (as released); a word counts as creaky at ≥ 0.5.

| set | words | creaky (Knarr) | F4N2 | agree | utterance-final | other words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESD Neutral | 2,464 | 22.0 % | 23.8 % | 94.0 % | 49.7 % | 16.6 % |
| ESD Sad | 2,548 | 17.3 % | 20.4 % | 95.1 % | 35.0 % | 14.1 % |
| ESD Surprise | 2,509 | 11.4 % | 10.6 % | 98.1 % | 25.0 % | 8.8 % |
| ESD Angry | 2,495 | 11.0 % | 9.6 % | 97.0 % | 39.5 % | 5.6 % |
| ESD Happy | 2,540 | 9.4 % | 9.3 % | 97.3 % | 27.0 % | 6.2 % |
| MSP-Podcast | 48,945 | 10.5 % | 8.5 % | 95.3 % | 24.7 % | 9.6 % |
| MAGES | 1,677 | 16.0 % | 16.6 % | 95.8 % | 59.8 % | 9.2 % |

Creak is most frequent in neutral and sad acted speech and least in happy and angry speech, as expected from the lower and falling pitch of
the former; in every set it is two to six times more frequent on the utterance-final word. The two detectors agree on 94–98 % of words, so
the table describes them more than it validates them: on English they share any bias, and labels are needed.

**Round 6** (291 words, labelled 2026-11-26: 118 creak, 163 modal, 7 no speech, 3 unsure; 115 creak words with marked stretches). Pools: Knarr 0.3–0.7 (160), the three seeds spread by ≥ 0.4 (50), Knarr and F4N2 apart by
≥ 0.5 (36 found of 60 asked), anchors ≥ 0.85 and ≤ 0.03 (15 each) and 15 hidden repeats of band words; words ≥ 0.08 s, at most 2 per
utterance and 12 per speaker, shares ESD 40 % (emotions in turn), MSP-Podcast 45 %, MAGES 15 %. Scores are not shown. The words are on two
pages with the same codes: a listening page (word ± 2 s, creak / modal / can't tell / bad clip) and the inspection page of section 4 built
with `knarr.inspect.item` (`knarr-inspect --parts 2`, since the 291 words with clips come to 15 MB). Building the second page found a bug in
the inspection page: it read each view's height back from the canvas after setting the canvas's pixel height, so on a screen with a pixel
ratio of 2 every redraw doubled the view, and a resize observer redrew it again; 1.4.1 keeps the height apart and redraws on width changes
only. The labels fine-tune Knarr on English under the same rules as the Swedish rounds (never the test set).

### 7.1 Low pitch or creak: a labelling problem

Labelling round 6, the annotator found the hardest decision to be *when low pitch becomes creak*. The hidden repeats show it: the same
word got the same label twice in only 9 of 15 cases, and the four creak words labelled modal the second time were all lower than the
speaker's usual pitch but regular. To see which cues the labels follow, every round-6 word was measured with REAPER (as the inspection
page draws it) against its speaker's median F0 (all voiced frames of up to 40 of the speaker's utterances):

| cue (word) | AUC for the creak label | creak median | modal median |
| --- | ---: | ---: | ---: |
| F0 median / speaker median | 0.66 (lower = creak) | 0.84 | 0.95 |
| F0 10th percentile / speaker median | 0.64 (lower = creak) | 0.68 | 0.78 |
| cycles below 0.55 × speaker median | 0.59 | 0 | 0 |
| periods longer than two speaker periods | 0.58 | 0 | 0 |
| median jitter of consecutive periods | 0.58 | 0.024 | 0.018 |
| consecutive periods differing by > 20 % | 0.54 | 0.03 | 0.02 |
| Knarr v2 | 0.64 | 0.58 | 0.45 |

Inside the stretches the annotator marked as creaky, F0 is at a median 0.81 of the speaker's, yet only 26 % of the stretches have any of
the classic creak cues (≥ 20 % of cycles below 0.55 ×, ≥ 20 % period jumps, ≥ 10 % separated pulses). Of the words that are low (10th
percentile < 0.75 × speaker) but regular (< 10 % jumps), 46 % were called creak, against 65 % of the low and irregular words and 33 % of
the words that are neither. So in round 6 the label followed *lowered pitch relative to the speaker* more than period irregularity, and
the low-but-regular zone was split almost evenly. This is not unusual: creak is defined by voice quality (irregular, widely spaced,
damped pulses, often low), but low F0 is its most audible correlate, and the line between the low end of modal voice and creak is not
sharp in the literature either. REAPER also marks pulses less reliably in creak than in modal voice, so the irregularity cues
underestimate it; the labels may be right where the cues are silent.

For a detector this matters twice. Labels that follow pitch lowering teach it to call phrase-final low pitch creak, which is what
Knarr's own errors look like (section 3: creak is most frequent at the phrase end, where pitch falls anyway). And an evenly split
boundary zone caps the agreement any detector can reach on such words.

**Proposed fix.** (1) A stated rule: low pitch alone is not creak; a word is creaky when at least one of (a) single pulses are audible at
half speed, a rattle instead of a tone, (b) the cycles are irregular (period jumps, alternation), (c) pulses are separated by near-silence
in the waveform or the pitch falls below 0.55 × the speaker's median. (2) A third label, *low, not creak*, for words that are lower than the
speaker usually is but regular and tone-like; it is trained as modal but kept apart, so the detector's confusion of low pitch with creak
can be measured and, if needed, weighted. (3) Page aids that make the rule checkable: the speaker's median F0 and 0.75 × and 0.55 × of it
on the pitch view, and the cue numbers (F0 relative to the speaker, cycles below 0.55 ×, period jumps, gaps) for the word, the selection
and each marked stretch. (4) Words sampled by these cues rather than by a detector, so the boundary is labelled densely. A later option on
the model side is a separate low-pitch head (F0 relative to the speaker as a frame target), so the creak head need not absorb pitch
lowering.

### 7.2 Round 7: the low-pitch boundary

163 new English words from the same three corpora (55,424 candidates: words ≥ 0.08 s with ≥ 6 REAPER cycles, round-6 words excluded; 972
speakers), sampled by the cues above (seed 7; at most 2 per utterance and 8 per speaker): low but regular (10th percentile 0.55–0.85 ×
speaker, < 10 % cycles below 0.55 ×, < 10 % jumps, no gaps; 70), low and irregular (10th percentile < 0.8 × and ≥ 20 % jumps or ≥ 10 % gaps;
30), very low (≥ 30 % of cycles below 0.55 ×, < 15 % jumps, possible vocal fry; 20), irregular at normal pitch (median ≥ 0.9 ×, ≥ 20 % jumps;
15), modal anchors (median 0.95–1.15 ×, < 5 % jumps, Knarr < 0.05; 10), the six round-6 words whose repeat got another label (new codes),
and 12 hidden repeats of low-but-regular words. Labels: creak, modal, low not creak, unsure, no speech, with creaky stretches as before. The
page is the inspection page with the rule, the reference lines and the cue readout above; items carry `spk_f0`, the speaker's median F0.

### 7.3 Knarr n: fine-tuned on round 6

Knarr n is Knarr z (the v3 candidate: v2 + rounds 3 and 4 + EGG windows of the EGG corpora's training speakers) trained further with the
268 round-6 words labelled creak or modal (115 creak; hidden repeats, unsure and no-speech words left out), under the rules of the Swedish
rounds: round-6 rows weighted as the other rounds, a creak word with marked stretches trained on the stretches' extent, development
speakers (crc32 % 5 = 0) used only to choose the step, never the Swedish test set or the reserved Spontal channels; 3 seeds, 2,000 steps,
the best development step kept. English is evaluated by speaker-fold cross-validation: the words are split into three folds by speaker,
and each word is scored by the three-seed model trained without its fold. All other detectors are scored as before (centred 150-frame
window, pooled top-3 frames, no voicing gate; CreaPy and DeepFry as in the creak bench).

| detector | English round 6 (CV) | 95 % CI | ESD | MSP-Podcast | MAGES |
| --- | ---: | --- | ---: | ---: | ---: |
| Knarr n | 0.713 | 0.66–0.77 | 0.695 | 0.702 | 0.726 |
| Knarr x | 0.716 | 0.65–0.78 | 0.669 | 0.702 | 0.780 |
| Knarr w | 0.692 | | | | |
| Knarr z | 0.686 | 0.62–0.75 | 0.684 | 0.679 | 0.691 |
| Knarr v2 (released) | 0.664 | 0.60–0.73 | 0.659 | 0.637 | 0.631 |
| DeepFry (creak where voiced) | 0.616 | | | | |
| F4N2 | 0.582 | 0.50–0.66 | 0.613 | 0.572 | 0.643 |
| CreaPy (share of frames ≥ 0.75) | 0.508 | | | | |

Paired speaker bootstrap: n − z +0.027 (−0.003 to +0.059), n − v2 +0.049 (+0.005 to +0.096), n − F4N2 +0.130. The round-6 words were
chosen where Knarr v2 was unsure or disagreed with F4N2, so these figures describe hard words, not English speech at large; the
annotator's own repeat agreement (9 of 15) also caps them. n trained on all folds scores 0.987 on the same words: it fits them, so only the
cross-validated figure is a test.

| set | Knarr v2 | Knarr x | Knarr z | Knarr n | best other |
| --- | ---: | ---: | ---: | ---: | --- |
| Swedish test set | 0.881 | 0.894 | 0.895 | 0.895 | DeepFry 0.793 |
| Swedish rounds (development speakers) | 0.862 | 0.868 | 0.864 | 0.870 | |
| DanPASS stød (da) | 0.734 | 0.730 | 0.743 | 0.741 | DeepFry 0.727 |
| Buckeye tags (en)¹ | 0.926 | 0.933 | 0.929 | 0.934 | DeepFry 0.814 |
| AVID (en, EGG) | 0.976 | 0.971 | 0.994 | 0.994 | |
| CMU ARCTIC jmk (en, EGG) | 0.791 | 0.764 | 0.782 | 0.795 | |
| PTDB-TUG (en, EGG) | 0.828 | 0.812 | 0.839 | 0.839 | DeepFry 0.858 |
| TAVA (en, EGG) | 0.694 | 0.606 | 0.879 | 0.892 | |
| Saarbrücken healthy (de, EGG) | 0.891 | 0.858 | 0.934 | 0.931 | |
| FLombard (fr, EGG) | 0.882 | 0.874 | 0.915 | 0.914 | |
| mean, held-out human-labelled sets (without round 6)¹ | 0.851 | 0.856 | 0.858 | 0.860 | |
| mean, held-out EGG sets | 0.844 | 0.814 | 0.890 | 0.894 | |

¹ Corrected 2026-12-02 (section 11.5): the Buckeye row first read 0.567 / 0.564 / 0.556 / 0.556 and the human-set mean
0.761 / 0.764 / 0.764 / 0.766, from misaligned stored features.

On the Swedish test set's pool-weighted AUC (each word weighted by its stratum's share), n is 0.856 against z's 0.874.

**Reading.** The English labels help a little on English hard words (+0.03 over z) and do not hurt elsewhere: Swedish, Danish and the EGG
sets are unchanged within noise, with the best means of all versions. But x, which saw no English labels, is as good as n on round 6, so
the gain over the earlier versions is not yet clear. Knarr n is not released; the plan is to train once more on rounds 6 and 7 together,
round 7 labelled with the rule of section 7.1 and the *low, not creak* class kept apart, and to report it against the same tables.

### 7.4 Round 7 labelled, and Knarr o

Round 7 was labelled with the rule of section 7.1 (2026-11-26), and ten words of a further American English talker (talker A of section
8, a mediator in the lab's task-dialogue recordings; Lameris, Székely & Gustafson, LREC-COLING 2024) were added to the same page and
labelled on 2026-11-28: 173 labels, 67 modal, 38 low not creak, 34 room echo, 30 creak, 4 no speech. All 34 echo labels are MSP-Podcast
words, and MSP-Podcast is therefore left out of training altogether (its round-7 words are kept for evaluation only, as false alarms on
reverberant speech). On the 116 ESD / MSP-Podcast / MAGES words labelled creak, modal or low (hidden repeats left out; 27 creak, 32 low),
the labels now follow the classic cues, unlike round 6: AUC for creak against the rest, cycles below 0.55 × the speaker's median 0.80,
separated pulses 0.77, F0 10th percentile 0.76 (lower = creak), period jumps 0.75, word median F0 only 0.65; Knarr v2 0.88, F4N2 0.86;
Knarr v2 creak against *low, not creak* 0.82.

**Knarr o** = Knarr n + the 41 round-7 rows (ESD, MAGES and talker A; hidden repeats left out; *low* trained as modal, the flag kept),
weighted as rounds 4 and 6 (twice as likely as the other human rows); English speaker folds as for n, with the round-7 rows of the fold left
out too. o changes nothing measurable (table in 8.3): 41 words are too few.

## 8. Speaker habit and state: Round 8

A binary "creaky or not" label cannot tell a speaker who creaks on most words from a speaker who creaks to signal something. This section
measures the problem, collects labels that are relative to the speaker, and tests two ways of using them (2026-11-28).

### 8.1 Measurements before labelling

**Speaker-relative creak at turn ends.** Knarr v2 on every word of the podcasts, the SR programmes and interviews and one two-party
podcast (2,244 speakers; 1.26 M pauses ≥ 0.25 s, 16 % of them a change of speaker). A speaker's baseline is the mean Knarr score over their
phrase-interior content words. AUC of the last word's score for a speaker change against a hold:

| | AUC change vs hold |
| --- | ---: |
| pooled, raw Knarr | 0.568 |
| pooled, Knarr − speaker baseline | 0.581 |
| pooled, z-score within speaker | 0.583 |
| within speaker, low-baseline third (interior creak ≤ 0.13) | 0.637 (78 % of speakers > 0.55) |
| within speaker, middle third | 0.596 |
| within speaker, high-baseline third (≥ 0.27) | 0.558 (53 % > 0.55) |
| within speaker, interior creak > 0.45 (216 speakers) | 0.534 |

For habitual creakers the *amount* of creak at a turn end carries almost no information, partly because Knarr saturates near 1 for them.

**Mechanism heads.** Knarr inherits F4N2's EGG-pretrained mechanism heads (irregularity, inter-pulse dispersion, period-2/3 alternation,
long periods, voicing support, log F0, contact). For 50 high-baseline speakers (interior Knarr ≥ 0.40) and 48 low-baseline speakers (≤ 0.10),
each with ≥ 15 changes and ≥ 15 holds (their richest recording; up to 40 change words, 40 hold words and 60 interior words; each head
averaged over the word's frames and three seeds), within-speaker AUC for change against hold, median over speakers:

| head | high baseline (share of speakers > 0.55) | low baseline |
| --- | ---: | ---: |
| creak percept (Knarr's score) | 0.551 (50 %) | 0.666 (79 %) |
| irregularity | 0.701 (94 %) | 0.693 (96 %) |
| inter-pulse dispersion | 0.685 (94 %) | 0.716 (94 %) |
| period-2/3 alternation | 0.636 (68 %) | 0.676 (92 %) |
| long period | 0.614 (72 %) | 0.695 (92 %) |
| voicing support, lower | 0.659 | 0.639 |
| log F0, lower | 0.585 | 0.670 |
| contact quotient | 0.566 | 0.498 |

The percept stops working for habitual creakers, but the mechanism heads do not: before a change of speaker their final words become more
irregular and less voiced, as strongly as in low-baseline speakers. So they mark turn ends by creak type and voicing rather than amount.
Caveats: the heads are uncalibrated EGG-trained logits; final words before a change are also quieter and longer, which this test does not
control; one recording per speaker.

**One talker, different activities.** Talker A (American English, median F0 101 Hz; 4,303 utterances) by session phase, phases read off
his transcripts by two local LLMs (gemma4:26b and qwen3.6:27b; they agree on 87.4 % of utterances; *self-directed* only where both agree),
Knarr n ≥ 0.5 per word:

| phase | utterances | creaky words | interior | utterance-final | F0 re his median |
| --- | ---: | ---: | ---: | ---: | ---: |
| monologue (welcome, instructions) | 455 | 21.9 % | 22.0 % | 66.8 % | 1.02 |
| small talk | 807 | 28.4 % | 26.7 % | 64.8 % | 1.00 |
| guidance | 2,904 | 36.9 % | 35.9 % | 74.5 % | 0.99 |
| self-directed (fixing the interface) | 59 | 58.4 % | 56.7 % | 81.4 % | 0.88 |

Phrase-interior creak rises from 22 % to 57 % with the activity, with a 12 % drop in pitch: a state effect inside one voice.

### 8.2 Round 8: labels relative to the speaker

**Scheme.** Per speaker, a profile first (habitual creak 0–3, from a page of the speaker's typical utterances with their bands of each
measure: 10th percentile, median and 90th percentile over 120 other utterances of the speaker, interior and final separately). Then per
word inside whole breath groups: −1 less, 0 as usual, +1 more, +2 much more creaky than *this speaker usually is* (keys, or Shift + key
for the whole utterance). The page shows the waveform, spectrogram and the mechanism-head lanes with the speaker's bands. The annotator
cannot reliably hear creak subtypes, so no type question is asked; type comes only from the heads.

**Groups** (2026-11-28; 11 speakers, 269 items; without hidden repeats and 2 bad items 239 utterances, 2,939 labelled words: 0 2,230,
+1 499, +2 93, −1 117):
A, talker A, utterances stratified by session phase (67 utterances); B, four habitual Swedish creakers from broadcast and recorded speech
(68); C, two Swedish speakers each heard in a read radio monologue and in a radio interview (66); D, a speaker from a read radio monologue, a
podcast host and two Spontal speakers, with mid and low baselines (68). Profiles as rated: A 3; B 3, 3, 2, 2; C 1, 2; D 0, 2, 0, 1. Repeat agreement (exact):
A 0.67 (within ±1 0.98), B 0.82, C 0.91, D 0.87 (within ±1 1.00 in B and D).

**Results.**
- Talker A: mean relative label by phase monologue 0.06, small talk 0.30, guidance 0.34, self-directed 0.91 (68 % of words "more"). The
  listener did not see the phases. "More than usual" matches Knarr (word AUC 0.79), long periods (0.77) and period alternation (0.75), less
  so lower HNR (0.67) and voicing (0.64), and not irregularity (0.58).
- D: for the two low-habit speakers "more" is almost only phrase-final (53 % and 40 % of final words, 8 % and 7 % of interior words):
  positional creak on a modal habit. The podcast host's "more" is spread through the phrase. Pooled AUC for "more": Knarr 0.79, long period
  0.69, alternation 0.67, irregularity 0.60. Knarr fails on one low male Spontal voice (AUC 0.54, F0 106 Hz).
- B (habitual): Knarr 0.70, long period 0.69, alternation 0.66, irregularity 0.64; per speaker irregularity 0.66–0.70 for three of the four,
  in line with section 8.1. The fourth, an actor reading, is the exception: his "more" is slower periods (0.73), not irregularity (0.46), and
  he is the only speaker with "less than usual" words (13 %).
- C: one speaker is below his habit in the read monologue (mean −0.28) and above it in the interview (+0.26, 25 % "more"): state; the other
  is the same in both (+0.07, +0.06): trait. Knarr's word shares agree (4 % vs 26 %; 67 % in both). Pooled AUC for "more": alternation 0.79,
  long period 0.78, dispersion 0.75, Knarr 0.73, irregularity 0.72, lower CPP 0.72.

### 8.3 Knarr p: ranking on the relative labels

The relative labels never enter the creak/modal BCE. **Knarr p** = Knarr o + a ranking batch of 16 pairs per step: a speaker, one of their
words marked ≠ 0 and a word of the same speaker at another level; loss 0.5 × softplus(−(s_hi − s_lo)), where s is the mean of the word's
top-3 frame creak *logits* (the frames of the detector's own pooled score, before the sigmoid, which saturates for habitual creakers; the
mean frame probability was tried first and ranked worse at the start, 0.754 against 0.803). Clips are cut from the page's own PCM, so the
model hears what the annotator heard. The step is still chosen on the Swedish development rows. For a speaker-held-out evaluation p is also
trained four times without one person fold (0: A; 1–3: three or four of the Swedish speakers each), each fold run dropping every other row
of those persons. Measure: within-speaker AUC of "more" (+1, +2) against "as usual" (0), mean over the 11 persons; "less" (0 against −1)
for the 4 persons with ≥ 5 "less" words; person bootstrap for differences. Gates declared before the runs: p better than o on Round 8 for
all three seeds, and the Swedish test AUC and English CV AUC not lower by more than 0.01.

| model | more | less | rho | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F4N2 | 0.779 | 0.652 | 0.355 | 0.721 | 0.742 | 0.786 | 0.827 |
| Knarr v2 | 0.792 | 0.691 | 0.378 | 0.764 | 0.757 | 0.808 | 0.827 |
| Knarr n | 0.807 | 0.665 | 0.393 | 0.784 | 0.769 | 0.823 | 0.842 |
| Knarr o | 0.805 | 0.662 | 0.393 | 0.783 | 0.768 | 0.819 | 0.842 |
| Knarr p (speaker CV) | 0.810 | 0.674 | 0.400 | 0.782 | 0.774 | 0.830 | 0.842 |

p − o: more +0.005 (−0.002 to +0.010), less +0.012 (−0.004 to +0.024). Per seed, "more": o 0.802 / 0.790 / 0.801, p 0.801 / 0.792 / 0.805,
so the all-seeds gate fails by 0.001. Elsewhere:

| set | n | o | p |
| --- | ---: | ---: | ---: |
| Swedish test AUC | 0.895 | 0.891 | 0.899 |
| Swedish test, pool-weighted | 0.856 | 0.835 | 0.835 |
| English round 6, speaker CV | 0.713 | 0.719 | 0.730 |
| Swedish rounds, development persons | 0.870 | 0.872 | 0.863 |
| mean, held-out human / EGG sets | 0.755 / 0.894 | 0.755 / 0.896 | 0.759 / 0.895 |

p is marginally better almost everywhere, every gain inside its interval. A speaker-blind detector learns little of "more than this
speaker usually is" from 11 speakers whose cues differ. Knarr n stays the default; o and p are not released.

### 8.4 A speaker-aware model on top of Knarr

Knarr not retrained: small models on per-word measures, leave one person out (11 folds, persons weighted equally). Measures: Knarr n's
top-3 logit, top-3 and amount; the page's lanes averaged over the word (20 ms: creak percept, irregularity, dispersion, alternation, long
period, voicing; 10 ms: CPP, HNR, H1–H2, intensity); F0 median and 10th percentile in semitones re the speaker; voiced share; position
(relative position, final, first, words to the end, utterance length, duration and duration re the utterance median, pauses);
speaker-relative z of every lane against the speaker's band (final band for the last word, interior band otherwise; (x − median) / ((p90 −
p10) / 2.56)); trait (the speaker's interior band medians, F0 median, Knarr's interior and final creak shares, all from audio). Models fixed
before the run: M0 Knarr n alone; M1 Knarr's z against the band; M2 speaker-blind logistic regression (raw + position); M3
speaker-relative (z + position + Knarr); M4 = M3 + trait + Knarr interior share × every z (primary); M5 gradient boosting on everything.
Pre-declared test: M4 beats M0 on "more" with the person-bootstrap interval above 0, and beats M2.

| model | more, per person | less | rho | more, pooled over persons* |
| --- | ---: | ---: | ---: | ---: |
| M0 Knarr n | 0.807 | 0.665 | 0.393 | 0.758 |
| M1 Knarr z vs band | 0.731 | 0.682 | 0.328 | 0.740 |
| M2 speaker-blind LR | 0.797 | 0.710 | 0.373 | 0.754 |
| M3 speaker-relative LR | 0.796 | 0.689 | 0.375 | 0.781 |
| M4 speaker-aware LR | 0.793 | 0.691 | 0.368 | 0.788 |
| M5 boosting | 0.798 | 0.625 | 0.384 | 0.786 |

\* one threshold across speakers; added after the first run, not pre-declared.

The test fails: M4 − M0 on "more" −0.014 (−0.036 to +0.006). Within a speaker nothing beats Knarr's own score, and the user's "more" is
not relative to a position-specific norm (M1 is worse). Pooled across speakers the speaker-relative models gain about +0.03 (M4 − M0
+0.030, −0.016 to +0.059), the direction one threshold across speakers needs, but not established with 11 speakers. Human ceiling from the
293 repeated words: the annotator's second label against the first, per person 0.796 (Knarr n 0.841), pooled 0.833 (Knarr n 0.746). Within a
speaker Knarr already ranks words about as consistently as a second listening; across speakers the labels carry a speaker-relative part
Knarr lacks. The habit ratings follow Knarr's interior (Spearman 0.74) and final (0.77) creak shares and low F0 (−0.77), not irregularity
(0.05).

## 9. Where Knarr fails, and what the data can still give

A diagnosis on 2026-11-29, nothing trained. The Swedish test set was used for error analysis and once per probe for orientation; nothing
was chosen on it.

### 9.1 The evaluation cannot see the real distribution

The test set (2026-11-17: 276 words of held-out speakers of Spontal, the SR interviews, Spanarna and Nord-Parl 2) is stratified by five
F4N2 score bins; its pool-weighted AUC weights each word by its stratum's share of the corpus. Bootstrap of the 274 labelled words (2,000 resamples):

| model | AUC (95 % CI) | pool-weighted (95 % CI) |
| --- | --- | --- |
| Knarr v2 | 0.881 (0.839–0.919) | 0.881 (0.781–0.965) |
| Knarr z | 0.895 (0.859–0.929) | 0.874 (0.767–0.966) |
| Knarr n | 0.895 (0.857–0.930) | 0.856 (0.737–0.974) |
| Knarr p | 0.899 (0.860–0.932) | 0.835 (0.702–0.968) |

The effective sample size of the pool weighting is 41 of 274 words: the 19 Nord-Parl 2 words in F4N2's 0–0.1 bin carry 67 % of the pool,
each weighing 12,716. Paired differences: n − z −0.016 (−0.082 to +0.031), p − n −0.019 (−0.075 to +0.016). So the "pool-weighted not lower"
gates of sections 7.3 and 8.3 could not detect anything, and the apparent fall from z to p is two or three words. At the pool-weighted
prevalence (19 % creak) Knarr n's precision and recall are 0.47 / 0.63 at 0.1, 0.60 / 0.53 at 0.5 and 0.78 / 0.29 at 0.9, estimates resting
on those 41 effective words. By corpus: Nord-Parl 2 0.846, Spanarna 0.891, Spontal 0.899, SR interviews 0.924.

### 9.2 Error classes

Knarr n on the test set (TP creak ≥ 0.5, FN creak < 0.3, TN modal < 0.3, FP modal ≥ 0.5), medians:

| | n | top-3 logit | irregularity | long period | F0 (st re unit) | level (dB re loudest word) | duration re unit | pause after | VAP p_yield |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP | 95 | 5.78 | −0.89 | −2.66 | −1.97 | −8.5 | 1.70 | 0.35 | 0.29 |
| FN | 11 | −2.35 | −0.83 | −4.80 | −1.34 | −5.8 | 1.00 | 0.35 | 0.16 |
| TN | 117 | −5.69 | −1.93 | −5.89 | −0.04 | −5.8 | 1.33 | 0.06 | 0.08 |
| FP | 36 | 3.77 | −0.97 | −3.55 | −1.79 | −8.2 | 2.05 | 0.29 | 0.28 |

- False alarms: low, quiet, lengthened words, often before a pause, that the annotator heard as modal. Every mechanism head reads them like
  true creak: this is the low-pitch boundary of section 7.1. The Swedish test set has no *low, not creak* label to absorb it.
- Misses of two kinds: very quiet or aperiodic word ends (−11 to −18 dB re the loudest word, RMVPE finds no voicing), and short fillers and
  feedback or function words (*eh*, *ja*, *mm*, *och*, *jag*). The two heaviest misses are parliament-final words in the 0–0.1 bin.
- Not a timing problem: in Swedish round 4, 31 % of the marked creak stretches end > 30 ms after the aligned word end (14 % > 100 ms), but
  scoring with the word mask extended by 50 / 100 / 150 ms changes the test AUC from 0.895 to 0.890 / 0.887 / 0.887 and Round 8 from 0.807
  to 0.804 / 0.798 / 0.795, and the two heavy misses do not move.

### 9.3 What is not the bottleneck

**Backbone layers.** A linear probe per WavLM-large layer (the word's mean and max over its 20 ms frames, standardised; logistic
regression, L2, C = 0.01; GroupKFold 5 by person over all absolute-labelled non-test words: 655 Swedish, 425 English, 96 Danish):

| layer | Swedish CV | English CV | Danish CV | Round 8 "more" | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 0.766 | 0.723 | 0.723 | 0.715 | 0.813 |
| L2 | 0.810 | 0.759 | 0.772 | 0.740 | 0.890 |
| L3 | 0.813 | 0.759 | 0.746 | 0.762 | 0.888 |
| L4 | 0.799 | 0.769 | 0.736 | 0.757 | 0.871 |
| L8 | 0.743 | 0.722 | 0.745 | 0.712 | 0.837 |
| L12 | 0.680 | 0.656 | 0.688 | 0.670 | 0.774 |
| L24 | 0.643 | 0.616 | 0.634 | 0.619 | 0.707 |
| L0+L3 (Knarr's input) | 0.821 | 0.772 | 0.743 | 0.765 | 0.881 |
| Knarr n (network) | | | | 0.807 | 0.895 |

Creak information peaks in layers 2–4 and falls with depth; F4N2's L0+L3 is the best input, and a linear readout comes within 0.014 of
Knarr on the test set. A deeper backbone or a larger network has little to gain; the labels are the limit.

**Speaker habit and absolute labels.** Subtracting the speaker's habit (logit n − β · logit of the speaker's Knarr v2 creak share over all
their words) gives test AUC / pool-weighted 0.894 / 0.860 at β = 0.25, 0.891 / 0.857 at 0.5, 0.879 / 0.842 at 1. Absolute labels answer
"is there creak", so speaker normalisation belongs only on a relative output (section 10.4).

### 9.4 Value of more data

The same probe, Swedish CV by person: keeping 25 / 50 / 75 / 100 % of the training speakers (5 draws) gives 0.727 / 0.778 / 0.800 / 0.813;
adding English gives 0.815, Danish 0.808; 8,000 pseudo-labelled words where F4N2 and Knarr agree, at weight 0.3, 0.812. Swedish human
labels are the most valuable data per word, with diminishing returns; labels aimed at the error classes should do better than random ones.

### 9.5 Co-learning with turn-taking and certainty models: stacking

The lab has two other per-word models for the same speech: a voice activity projection model (Mimi-VAP fine-tuned on 3,445 h of dialogue
turns; own-voice p_hold, p_yield, p_bc at each word end, and a cue classifier on the annotator's clip-end labels) and a word-certainty
tagger (lexical, position, prosody and VAP features). Feeding one model's outputs into another, by speaker- or clip-grouped
cross-validation:

| combination | without | with |
| --- | ---: | ---: |
| Knarr → certainty tagger, uncertain vs rest (3,251 words) | 0.786 | 0.784 |
| Knarr → VAP, yield vs hold at the annotator's clip ends (170) | 0.931 | 0.933 |
| VAP + certainty → creak, Round 8 within person (10 Swedish persons; with prosody and position) | 0.809 | 0.799 |
| VAP + certainty → creak, absolute labels (929 words; out-of-fold probe score) | 0.852 | 0.847 |
| VAP + certainty → creak, test set (speaker CV) | 0.895 | 0.891 |

Adding prosody and position as well gives 0.843 on the absolute labels and 0.878 on the test set. Creak and yielding are linked (the last
word creaks at 61 % of yield ends, 31 % of hold ends, 53 % of backchannel-inviting ends), but VAP
has already learned that; creak goes with certain, final words rather than with uncertainty. Exchanging current outputs adds nothing.
Co-learning has to bring in new information: controlled acoustic variation, new human judgements, or outcomes in synthesis (section 10).

## 10. Next steps started (2026-11-29)

### 10.1 A real-distribution evaluation sample

500 words drawn at random, not by any detector, so that AUC, precision and recall estimate the corpora themselves; from now on this
sample, not the balanced test set, decides between models. Pool: every word ≥ 0.08 s of the screened Swedish rows (an audio language check
removes rows with English speech) of speakers held out from creak training (crc32(speaker) % 10 = 0; Spontal by person, without the
reserved test channels), none of whom occurs in any Knarr training row, no test-set word. Groups (seed 29; ≤ 1 word per utterance, ≤ 4 per
speaker, 8 in the two corpora with only about 11 held-out speakers): Spontal 85, SR interviews 84, Spanarna 43, Nord-Parl 2 80, the other
radio and podcast corpora pooled 124 (from 18 corpora), plus 104 Nord-Parl 2 words in F4N2's 0–0.1 bin and 20 hidden repeats. The pool
sizes per group are kept, so results weight back to the corpora: a word weighs its stratum's pool over the stratum's labelled words, with
Nord-Parl 2 split into its 0–0.1 bin and the rest. Figures: the mean of the five groups' weighted AUCs, the pooled weighted AUC, per
group, the share of *low, not creak* words scored ≥ 0.5, weighted precision and recall, and paired bootstrap differences within strata.
Labels as Round 7 (creak / modal / low, not creak / unsure / no speech / echo, creaky stretches optional). The Nord-Parl 2 words were
later taken out (section 11.1).

### 10.2 Counterfactual creak

To test the false-alarm class directly, and to locate the annotator's own boundary, modal words are re-synthesised with creak added in
controlled ways. Tool: the creak tuner of the lab's formant_tracker project (HiFi-Glot F3C generator, 24 kHz, 10 ms conditioning frames):
the tract filter is analysed once from the unedited conditioning and shared by every version, and only the excitation is regenerated from
the edited conditioning, so all versions share the vocoder and its artefacts. Edits on the target word's frames only (40 ms ramps, F0 clamp
52 Hz): F0 × 0.85, × 0.70, × 0.55 (regular); period irregularity sd 0.20 (white) at the original F0; × 0.70 + sd 0.15 + 6 dB energy dip;
*fry*, every second glottal pulse of the excitation removed (60 dB, REAPER epochs on the excitation, 1 ms fades); and the tuner's
phrase-final glottalisation preset (× 0.8, sd 0.15, 20 ms ramps, 6 dB dip). Words: 20 that the annotator labelled modal and F4N2 scored
< 0.1, word F0 ≥ 118 Hz (so that × 0.55 stays above the generator's ~65 Hz floor), one per speaker, ten phrase-final and ten medial, from
Spontal and the SR interviews; clip = up to 2 s before the word end to 0.35 s after. A first pass that took any modal-labelled word drew
half its words from round 1's high-F4N2 stratum, the false-alarm class itself, where Knarr already scored 0.8–0.98 before any edit; it is
kept as a record only.

| version | achieved F0 ratio (median) | Knarr n median | Knarr n ≥ 0.5 |
| --- | ---: | ---: | ---: |
| original recording | 1.00 | 0.02 | 10 % |
| vocoder copy | 1.00 | 0.02 | 10 % |
| F0 × 0.85 | 0.87 | 0.06 | 15 % |
| F0 × 0.70 | 0.74 | 0.13 | 20 % |
| F0 × 0.55 | 0.80 (octave flips on some voices) | 0.66 | 75 % |
| irregular periods, sd 0.20 | 1.01 | 0.32 | 40 % |
| × 0.70 + sd 0.15 + dip | 0.74 | 0.50 | 50 % |
| fry (every 2nd pulse removed) | 0.52 | 0.95 | 70 % |
| phrase-final glottalisation | 0.81 | 0.39 | 45 % |

The vocoder copy does not create creak for Knarr. Knarr fires mainly when pitch falls to about 0.55 × the original, which the labelling
rule of section 7.1 also counts as creak; at × 0.70, regular, it fires on one word in five. The irregularity edit is weak (consecutive
periods differing by > 20 % rise from 4 % to 13 % of cycles, far below natural creak), and below ~65 Hz the generator renders an octave
up. The 180 versions (plus 10 hidden repeats) are on a blind listening page with the Round 7 labels and a *sounds synthetic* flag; the
labels will give the annotator's boundary per word and test whether Knarr's false alarms sit where the annotator hears low pitch but no
creak. If the edits pass as natural, matched pairs (same word, only phonation differs) become contrastive training material.

### 10.3 Round 9: one labelling pass for three models

300 words (+ 10 hidden repeats) of training-side speakers, chosen where Knarr is known to fail or the three models disagree, about a
third from Nord-Parl 2. Candidates from Knarr v2, F4N2 and the per-word VAP and certainty labels, three times oversampled (seed 9; ≤ 1 per
utterance and 3 per person per stratum), re-scored with Knarr n and REAPER cues against the speaker's median F0, then: *low_hi* 60 (Knarr
n ≥ 0.6, F0 10th percentile ≤ 0.85 × speaker, ≥ 5 voiced F4N2 frames, ≥ 0.15 s: the false-alarm class), *quiet_end* 50 (phrase-final,
Knarr n ≤ 0.3, ≤ 3 voiced F4N2 frames, VAP p_yield ≥ 0.3 or cue P(yield) ≥ 0.5: quiet aperiodic ends), *filler* 40 (half Knarr ≥ 0.5;
uncertain and certain contexts), *yield_nocreak* 40 (final, P(yield) ≥ 0.6, Knarr n < 0.15, speakers whose final words creak ≥ 50 % of the
time), *hold_creak* 40 (medial, p_hold ≥ 0.8, Knarr n ≥ 0.7, speakers with < 15 % creak), *unsure* 70 (Knarr n 0.3–0.7). Each word gets its
creak label (as Round 7) and, optionally, the end cue (hold, yield, invite a backchannel) for phrase-final words and marks on the words that
sound uncertain, so the same pass trains Knarr, the cue classifier and the certainty tagger. The next Knarr version (r) is n + Round 9, gated
on the evaluation sample of 10.1. Results in section 11.2.

### 10.4 Speaker-relative output: `knarr --relative`

The absolute score answers "is this word creaky?"; a habitual creaker scores high on most words. `knarr AUDIO WORDS --relative` adds
`rel_z`, the logit of the word's score as a z-score among all scored words of the call, and `rel_pct`, its percentile there; one speaker's
words per call, at least 100 (otherwise the columns stay empty). On Round 8 (all 11 speakers, Knarr n), pooled AUC of "more" against "as
usual": score 0.758, `rel_z` 0.783 (0.782 when the speaker's statistics come from only 100 of their words, 20 draws), `rel_pct` 0.777;
the mean of the top-3 logits behaves the same (0.759 → 0.785). Within one speaker the order does not change. Sections 8.4 and 9.3 explain
why this goes on a separate output and not into the score.

### 10.5 Knarr q: distillation from the turn-taking and certainty models

A cheap check of the last co-learning variant. **Knarr q** = Knarr n + three heads on the shared trunk (Linear 256 → 1) predicting, on the
word frames of the 12,808 Spontal utterance clips that already carry the voice-view frame targets, the VAP p_hold and p_yield at the word
end and the certainty tagger's p_unc (276,723 words, 3.1 M frames; BCE against the soft targets, weight 0.05, inside the existing
frame-target batch); the heads are dropped from the saved model, which therefore loads and scores exactly as n. Gate declared before the
runs: q replaces n only if it is better on the evaluation sample with a paired interval above 0, and not lower than n by more than 0.01 on
the Swedish test set and Round 8. Result: Swedish test AUC 0.895 (n 0.895), pool-weighted 0.855 (0.856), Nord-Parl 2 0.846 (0.846),
Round 8 within-person "more" 0.807 (0.807). As expected from section 9.5, the shared information is already in the trunk.

## 11. Knarr r, the default from Knarr 1.5.0 (2026-12-02)

### 11.1 The evaluation sample, labelled

Before labelling, the annotator took the Nord-Parl 2 words out of the sample (2026-11-30): parliament audio has strong room echo and is
slow to judge. The sample's 184 Nord-Parl 2 words (80 random, 104 from F4N2's 0–0.1 bin) are hidden, so it now estimates the four
non-parliament groups. The remaining words were labelled on 2026-12-01: 317 words with a creak, modal or *low, not creak* label (83 creak;
*low* counts as not creak), from Spontal 80 (22 creak), the SR interviews 80 (28), Spanarna 39 (7) and the other radio and podcast corpora
118 (26). Echo, unsure and no-speech words are left out; hidden repeats agree in 75 % of cases. All figures below are weighted back to the
corpora as described in 10.1. "Macro" is the mean of the four groups' AUCs, "pooled" the AUC over all words; precision and recall are at
the given score threshold.

| model | macro | pooled | Spontal | SR interviews | Spanarna | other | P / R at 0.5 | P / R at 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| F4N2 (ungated) | 0.792 | 0.758 | 0.888 | 0.776 | 0.750 | 0.753 | 0.67 / 0.43 | 0.86 / 0.24 |
| Knarr v2 (default until 1.4.1) | 0.828 | 0.772 | 0.926 | 0.798 | 0.821 | 0.766 | 0.65 / 0.47 | 0.65 / 0.39 |
| Knarr x | 0.846 | 0.796 | 0.923 | 0.801 | 0.871 | 0.789 | 0.66 / 0.50 | 0.83 / 0.35 |
| Knarr z | 0.846 | 0.797 | 0.918 | 0.799 | 0.875 | 0.791 | 0.68 / 0.46 | 0.79 / 0.42 |
| Knarr n | 0.841 | 0.790 | 0.916 | 0.804 | 0.862 | 0.783 | 0.63 / 0.43 | 0.78 / 0.39 |
| Knarr o | 0.841 | 0.811 | 0.915 | 0.814 | 0.826 | 0.808 | 0.63 / 0.42 | 0.84 / 0.38 |
| Knarr p | 0.841 | 0.803 | 0.926 | 0.789 | 0.848 | 0.800 | 0.79 / 0.42 | 0.88 / 0.28 |
| Knarr q | 0.842 | 0.790 | 0.915 | 0.806 | 0.862 | 0.783 | 0.63 / 0.43 | 0.78 / 0.39 |
| **Knarr r** | **0.848** | **0.806** | 0.922 | 0.817 | 0.853 | 0.801 | 0.66 / 0.42 | 0.84 / 0.38 |

Paired bootstrap differences within strata, against n (1,000 resamples): x +0.005 / +0.007, z +0.005 / +0.007, o −0.001 / +0.021
(−0.000 to +0.048), p −0.000 / +0.013, q +0.000 / −0.000, v2 −0.014 / −0.017 (macro / pooled); every interval includes 0.

**Reading.** Every Knarr version is ahead of F4N2, and the versions are within noise of each other. Spontal, the corpus Knarr was built
on, is easy (0.92–0.93). Radio and podcast speech is where Knarr is weakest (0.77–0.82): closer microphones, more varied voices and
studio processing. Recall at 0.5 is about 0.43 for every model: in the corpora as they are, Knarr at 0.5 misses more than half of the
words the annotator hears as creaky, and those misses are mostly the quiet, aperiodic word ends of section 9.2. The weighted share of
creaky words in these corpora is 23 %.

### 11.2 Round 9, labelled

The annotator also hid the 112 Nord-Parl 2 words of Round 9 (section 10.3) and labelled the other 198 on 2026-12-01: 191 words
excluding hidden repeats, 81 creak, 95 modal, 6 *low, not creak*, 4 echo, 4 no speech, 1 unsure. Hidden repeats got the same label 4
times out of 7. By stratum, using the selection score Knarr n:

| stratum (section 10.3) | words | creak by ear | Knarr n AUC |
| --- | ---: | ---: | ---: |
| *low_hi*: Knarr n ≥ 0.6 on low pitch (expected false alarms) | 35 | 80 % | 0.833 |
| *hold_creak*: medial, VAP says hold, Knarr n ≥ 0.7 | 29 | 72 % | 0.864 |
| *filler* | 21 | 71 % | 0.867 |
| *unsure*: Knarr n 0.3–0.7 | 43 | 23 % | 0.432 |
| *quiet_end*: final, Knarr n ≤ 0.3, little voicing | 35 | 17 % | 0.760 |
| *yield_nocreak*: final, yield, Knarr n < 0.15, habitual creakers | 28 | 4 % | 0.385 |
| all | 191 | 42 % | 0.853 |

The suspected false alarms were mostly real: 80 % of the low-pitched words that Knarr scored high were heard as creaky, and only 6 %
as *low, not creak*. So the false-alarm class of 9.2 is smaller in the training corpora than the test set suggested. Knarr's 0.3–0.7
band is a coin toss (AUC 0.43), which makes it the right place for more labels. The quiet ends hold most of the misses Knarr can
still learn: 17 % of them are creaky.

The other two models' parts of the round: 59 of the 78 phrase-final target words got an end cue (yield 37, hold 19, invite a
backchannel 3). The annotator gave no cue where the speech sounded read rather than conversational (Sommar 11 of 16 final words, the
dialogue corpora almost never). The cue classifier separates the annotator's yields from holds with AUC 0.92 (VAP p_yield 0.85), but it
calls 14 of the 19 read sentence ends "yield", so read corpora need their own treatment in the turn-cue labels. No word was marked uncertain, so
this round cannot check the certainty tagger.

### 11.3 Knarr r

**Knarr r** = Knarr n + Round 9: 182 words (81 creak, 95 modal, 6 *low* trained as modal) from 21 corpora. Of these, 161 train and 21 are
development words of the persons with crc32 % 5 = 0, added to the step-selection set. Nord-Parl is left out, and no speaker overlaps with
the evaluation sample. Creak words with marked stretches are trained on the stretches' extent, and Round 9 rows are weighted as the other
rounds. WavLM features are extracted on the Mac and checked against those used to select the words (r = 0.974 between Knarr n scores
recomputed from them and the stored ones). 3 seeds × 2,000 steps; best development steps 1,000 / 1,000 / 250. So r's training data is
v2's plus Swedish rounds 3, 4 and 9, English round 6 and the EGG-labelled windows (sections 4, 7.3); rounds 7 and 8 (Knarr o and p) are
not in it.

The gate was declared before training, as for q: r replaces n only if it is better on the evaluation sample with a paired interval
above 0, and not lower than n by more than 0.01 on the Swedish test set and on Round 8.

| measure | Knarr v2 | Knarr n | Knarr r | r − v2 (95 % CI) | r − n (95 % CI) |
| --- | ---: | ---: | ---: | --- | --- |
| evaluation sample, macro AUC | 0.828 | 0.841 | 0.848 | +0.020 (−0.009 to +0.054) | +0.007 (−0.005 to +0.019) |
| evaluation sample, pooled AUC | 0.772 | 0.790 | 0.806 | +0.034 (−0.018 to +0.090) | +0.016 (+0.001 to +0.034) |
| Swedish test set, AUC (274 words) | 0.881 | 0.895 | 0.897 | +0.016 (−0.000 to +0.034) words, (−0.005 to +0.035) speakers | +0.002 (−0.003 to +0.007) |
| test set women / men | 0.895 / 0.893 | 0.895 / 0.905 | 0.903 / 0.899 | | |
| test set, pool-weighted (effective n 41, 9.1) | 0.881 | 0.856 | 0.846 | | |
| Round 8 within person, "more" vs "as usual" (top-3 logit) | 0.792 | 0.807 | 0.807 | | |
| robustness: mean score change, 8 channel conditions | 0.074 | | 0.082 | | |
| robustness: words crossing 0.5, sum of 8 conditions (198 words) | 129 | | 107 | | |

Cross-corpus bench (as in 7.3; AUC; seen sets left out of the means; round 6 is in r's training, so its English row is not a test):

| set | Knarr v2 | Knarr n | Knarr r | best other |
| --- | ---: | ---: | ---: | --- |
| Swedish test set | 0.881 | 0.895 | 0.897 | DeepFry 0.793 |
| Swedish rounds (development speakers) | 0.862 | 0.870 | 0.873 | |
| DanPASS stød (da) | 0.734 | 0.741 | 0.746 | DeepFry 0.727 |
| Buckeye tags (en)¹ | 0.926 | 0.934 | 0.934 | DeepFry 0.814 |
| AVID (en, EGG) | 0.976 | 0.994 | 0.994 | |
| CMU ARCTIC jmk (en, EGG) | 0.791 | 0.795 | 0.767 | |
| PTDB-TUG (en, EGG) | 0.828 | 0.839 | 0.842 | DeepFry 0.858 |
| TAVA (en, EGG) | 0.694 | 0.892 | 0.895 | |
| Saarbrücken healthy (de, EGG) | 0.891 | 0.931 | 0.928 | |
| FLombard (fr, EGG) | 0.882 | 0.914 | 0.909 | |
| mean, held-out human-labelled sets (without round 6)¹ | 0.851 | 0.860 | 0.863 | |
| mean, held-out EGG sets | 0.844 | 0.894 | 0.889 | |

¹ Corrected 2026-12-02 (section 11.5); first published as 0.567 / 0.556 / 0.557 (Buckeye) and 0.761 / 0.766 / 0.768 (mean).

The gate passes on the pooled AUC (interval above 0) but not on the macro AUC; the gate's wording did not say which. The test set and
Round 8 are not lower. Against v2, the model released until now, r is ahead on all three evaluations: the evaluation sample, the test
set and Round 8. Its precision at 0.9 rises from 0.65 to 0.84. No single difference has an interval clear of 0; the case for r is that
it gains on three independent sets.

On degraded audio (development words, the eight conditions of the v2 robustness test), r's scores move slightly more on average than
v2's: mean absolute change 0.082 against 0.074 (Knarr e had 0.123). The mean signed change stays near zero (−0.03 to +0.05), and fewer
words cross 0.5 in seven of the eight conditions. AUC under degradation is within ±0.017 of v2's in every condition.

English: r keeps n's English training (round 6) and adds only Swedish words. Its English cross-validated AUC was not rerun, so n's
0.713 (section 7.3) stands as the estimate.

### 11.4 Knarr 1.5.0

r became the default on 2026-12-02 (the owner's decision). The package ships `knarr/weights/knarr_r.npz`: the three seeds with the
training-only heads (`v_*`, `d_creak`) removed and the feature normalisation, written by `tools/export_knarr_r.py`. Its SHA-256 is in
`MANIFEST_knarr.json` and checked at load. `CreakDetector(model="knarr_v2")` (and `--model knarr_v2`) gives the previous default
(`MANIFEST_knarr_v2.json`); `knarr_e` and `f4n2` are unchanged. The network, features and scoring rule are those of v2, so scores are on
the same scale. On the evaluation sample, 23 % of the words (weighted) are creaky. At 0.5, r marks 14 % of them (v2 16 %, F4N2 14 %), with a mean score of 0.18 (v2 0.19). A fixed threshold therefore counts slightly less creak than with v2, and both under-count it. The context model (`context_v1.json`, section 5) is unchanged. It was trained on Knarr v2's decisions and is a
separate view; `knarr-inspect --pick disagree` now compares it with r. The packaged model reproduces the training scorer on the 198 clean development words of the robustness test (Pearson 0.999999, largest difference 0.006, every word on the same side of 0.5), and `model="knarr_v2"` reproduces the 1.4.1 scores exactly. On the README's example (a 7-second Swedish recording), the two phrase ends that v2 scored 0.59 and 0.71 get 0.18 and 0.29 from r. The seeds disagree on them (0.01 / 0.39 / 0.12 and 0.01 / 0.67 / 0.20), and every version since v2 scores them lower: they are borderline words.

### 11.5 Erratum: the Buckeye bench (2026-12-02)

Knarr scored near chance on Buckeye's transcriber tags (`<VOICE=creaky>`, 1,061 words of speakers s01–s04; 0.56 against DeepFry's 0.81).
The cause was a bug in the feature extraction, not the detector. The extractor resumes an interrupted run by appending to its feature
file, but it saved its index only every 500 clips. One interrupted run on the Buckeye clips left about 382 clips of unindexed frames in the
file, so every later clip's offset pointed about 382 clips too early, and those words were scored on the wrong clip's features. Scoring
the same words from the audio with the released package gives Knarr r 0.934, Knarr v2 0.926 and F4N2 0.906. After the Buckeye features
were extracted again, the bench agrees (tables in 7.3 and 11.3). Pooling the frame evidence differently changes little: mean 0.940,
maximum 0.934, share of frames above 0.1 / 0.3 / 0.5 0.914 / 0.885 / 0.866, against 0.935 for the word score's top-3 pooling.

Every other stored feature set (the Swedish clips, Spontal in full, rounds 3–9, the EGG windows, the degraded copies) was checked: in
each, the indexed frames equal the file's frames exactly. So no released model and no Swedish result is affected. Ablation f (section 60
of the TTS report: Buckeye's tags as training labels) did use the misaligned features, so its result ("Buckeye's tags hurt Swedish") is
void. It has not been rerun: Knarr already scores the tags at 0.93 without them. The extractor now cuts a resumed file back to its index
before appending (`knarr_feats.py`).

## 12. Reproduction

The analysis scripts (`lung2_data.py`, `lung2_words.py`, `lung2_fit.py`, `knarr_context_fit.py`, `lung3_tables.py`, `lung3_balance.py`,
`lung3_hmm.py`, `lung3_planner.py`, `creak_view_data.py round4`) are kept with the lab's non-public analysis code, as the corpora are not
redistributable. The shipped model and the code that uses it are in this repository. Section 7: `en_prep.py` (sampling, MFA corpus
directories), `en_chain.sh` (alignment, then `en_score.py`: `CreakDetector(model="knarr")` and `"f4n2"`, `.score(y, sr, words)` per
utterance), `en_select.py report|select` (the table above; the round 6 pools), `en_inspect.py` (`knarr.inspect.item` per word),
`en_lowpitch.py` (section 7.1's cues, REAPER via `knarr.inspect.reaper`), `en_round7.py` (section 7.2's pools and items) and, for 7.3,
`knarr_data_r6.py` (round-6 clips and frame targets), `knarr_train.py n <seed> [steps] [fold]`, `knarr_en_eval.py` and the bench scripts, kept
with the same analysis code; ESD, MSP-Podcast and MAGES are licensed separately.

Sections 7.4–10, kept with the same non-public analysis code: `knarr_data_r7.py` and `knarr_data_r8.py` (Round 7 and 8 rows; Round 8 clips
cut from the page's own PCM), `knarr_train.py o|p|q <seed> [steps] [fold]` (p: Round 8 person folds r0–r3), `knarr_r8_eval.py` and
`r8_state.py` (8.3, 8.4); `creak_resid.py`, `creak_mech.py` and the phase scripts `joe_phase.py`, `joe_phase_combine.py`,
`joe_phase_stats.py` (8.1); `round8_build.py`, `round8_sv_build.py`, `round8_analyse.py`, `round8_sv_analyse.py` (8.2); `err_test.py`,
`knarr_heads.py`, `ext_test.py`, `layer_feats.py`, `probe_eval.py`, `probe_curve.py`, `creak_ctx.py`, `cert_creak_test.py`, `ctx_probe.py`,
`spk_habit.py` (9); `eval_build.py`, `eval_clips.py`, `knarr_evalsample.py` (10.1); `cf_select.py`, `cf_feats.py`, `cf_render.py` (calling
formant_tracker's `gate_k0c_make_clips.make_features`, `gate_k0_lowf0_render`, `creak_tuner.compose_conditioning` and
`cycle_deletion.apply_cycle_deletion`), `cf_items.py`, `cf_analyse.py` (10.2); `c2_build.py cand|score|select|items`, `knarr_data_r9.py`,
`r9_analyse.py` (10.3); `rel_check.py` (10.4); `c3_aux_targets.py` (10.5). The relative output is `knarr.cli.relative_scores` in this
repository. Knarr o, p and q are not released.

Section 11: `knarr_evalsample.py` (EVAL_MODELS / EVAL_REF choose the models and the reference of the paired bootstrap; Nord-Parl 2 dropped),
`r9_analyse.py`, `knarr_data_r9.py` and `r9_featcheck.py` (Round 9 rows and the feature check), `knarr_train.py r <seed>`, `knarr_eval.py`,
`knarr_boot_r.py` (test-set bootstrap against v2 and n), `knarr_r8_eval.py`, `knarr_robust.py r_compare`, `bench_score.py` and
`bench_eval.py`, `knarr_parity_r.py` (package against the training scorer), `buckeye_pool.py` (11.5), kept with the same analysis code. `tools/export_knarr_r.py`
in this repository writes `knarr_r.npz` and its manifest from the three checkpoints.
