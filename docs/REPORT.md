# Knarr: where creak occurs, and what the lungs have to do with it

Technical report, KTH Speech, Music and Hearing, 2026-11-22, section 7 added 2026-11-26, 7.1–7.3 the same day (Knarr 1.4.1); 7.4 and
sections 8–10 added 2026-11-29 (`knarr --relative`); section 11 (the evaluation sample and Round 9 labelled, Knarr r, the default model
of Knarr 1.5.0, and an erratum for the Buckeye bench) added 2026-12-02; sections 12 (the improvement round of 2026-12-10) and 13 (a code review of 2026-12-20) added 2026-12-22; section 14
(two reviews: a known problem at the end of long recordings, the size of the uncertainty, limitations) added 2026-12-26. Joakim Gustafson.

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

The lab has two other per-word models for the same speech: a voice activity projection model (Mimi-VAP fine-tuned on Swedish dialogue; own-voice p_hold, p_yield, p_bc at each word end, and a cue classifier on the annotator's clip-end labels) and a word-certainty
tagger (lexical, position, prosody and VAP features). (Corrected 2026-12-26: earlier versions said the first was trained on 3,445 h. That is the running
time of the corpora; 385 h of podcast, radio and studio dialogue were used, besides radio interviews and the face-to-face dialogues.) Feeding one model's outputs into another, by speaker- or clip-grouped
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

## 12. Improvement round of 2026-12-10: error profile, ablations s, t and u, zero-shot Jev views, and Round 10

The lab lead asked for the suggestions of an external report on improving Knarr (*Improving Knarr Creak Detection*) to be carried out, adapted to what we already knew. Sections 12.1–12.4 were written **before any training** (a pre-registration); the results are in 12.6. "The user" below is the lab lead, who is also the annotator of the creak rounds.

Hard exclusions for everything trained or mined here: the SPLIT_V4 TEST channels and every person recorded on them; the creak test set words; the evaluation-sample speakers; the NICE emphasis test; Nord-Parl and RixVox (not in the hi-fi list; Nord-Parl is also out of the evaluation because of room echo). GPU work ran on the Mac (MPS) and a second lab GPU; the main lab server was used for CPU work only.

### 12.1 The report, read against what we know

#### 12.1.1 The report's pictures, interpreted

| Image | What it shows | What we take from it |
|---|---|---|
| image1, image2 | Svap §6.5/6.6. Turn ends edited with HiFi-Glot F3C-2000 (final 0.35 s, 280 ends): change in p_shift by edit type. Inserted creak +0.03..+0.07, fall +0.02..+0.03, rise +0.015..+0.02, level −0.01..−0.03. The listening result: the creak recipe Svap rewards most was heard as synthetic in 9/15 words. A gentle fall plus energy decline was heard as natural creak in 8/15 (synthetic 1/15). Situation spread of the cue: casual dialogue SD 0.27, interview 0.15, read 0.11. | Svap rewards synthetic creak and falling pitch, so p_shift is **never a creak target**. Use it for stratification only. This matches our own finding: stacking VAP onto creak is negative in both directions. |
| image3–5 | Time resolution per view: creak events 10–20 ms, Mimi/Svap 40–80 ms (12.5 Hz), Jev-Tiny 160 ms, Toddler-Jev and Jev-35B whole-clip/8 s. Also a cost/role table. | Roles: Jev-Tiny = primary second view (160 ms streaming, Noul/Score heads). Jev-35B = offline auditor only (69.7 GB, see 2.3: not downloaded). Toddler-Jev = third view (whole-clip Choice). |
| image6 | A 4-stage pipeline. (1) Stratify (Svap, uncertainty, F0/energy/H1–H2) into a 200–400 h mining pool. (2) Debias the Jev teachers with counterfactual pairs (VoiceQualityVC/HiFi-Glot). (3) Upgrade the Knarr student: voicing/pitch heads, linear-softmax MIL pooling, mean teacher with phonation-preserving augmentation. (4) Tri-view consensus → pseudo-labels, disagreement → human micro-labelling, 2–3 rounds. | We follow stages 3 and 4. Stage 2 only where we have labelled counterfactuals (we don't yet: 1.2). |

#### 12.1.2 Already known (2026-11-29 to 12-02), and what changes because of it

| Report says | What we know | Adapted plan |
|---|---|---|
| Upgrade the frontend (waveform CNN / HuBERT) | Linear probe on WavLM L0+L3 = 0.881 vs Knarr n 0.895. The layer probe peaks at L2–L4. The backbone is not the bottleneck. | No new frontend. |
| Svap/uncertainty as co-learners | Stacking is negative both ways: R8 0.809 → 0.799; absolute 0.852 → 0.843; test 0.895 → 0.878. The distillation heads (Knarr q) changed nothing. | Use them for stratification only, and only via situation and turn-position strata. |
| Add DeepFry-style voicing + pitch heads | Knarr **already has** these heads: `v_sup` (voicing support, BCE), `v_lper` (log period, z-scored per speaker = speaker-relative pitch, Huber), DeepFry `d_creak`, and the EGG mechanism heads `sup`, `lf0`, `ipi`. But `d_voice` (DeepFry voicing) is loaded in the targets and never used in the loss. The voice terms carry only 0.1 × weight. | Ablation **s** (2.4): add `d_voice` and up-weight the voicing/pitch terms. |
| MIL pooling | Knarr pools the mean of the top-3 frame probabilities. | Ablation **t**: linear-softmax pooling. |
| Mean teacher | Not tried. Labelled data is small, and more Swedish labels still help (probe learning curve 0.727 → 0.813). | Ablation **u**. |
| Counterfactual debiasing | C1 counterfactual creak exists: 20 words × 9 arms. **Its labels could not be read back** (the page's store was no longer reachable, and no export exists on disk). Without the user's judgements we don't know which arms sound natural. | Counterfactuals are not used for training. Decided in 12.7. |
| Recall | Recall at 0.5 is ~0.42 (weighted) for every Knarr. | Round 10 targets the misses (P0 profile, 2.2). |

### 12.2 P0 findings (no GPU)

#### 12.2.1 Knarr r as it is (knarr_train.py recipe r, the default Knarr 1.5.0)

**Input.** WavLM-large layer 0 + layer 3 (2 × 1024 = 2048 dims) at 50 frames/s. The frame index of time t is
`fr(t) = floor((t − 0.0125)/0.02 + 0.5)`, so frames are 20 ms.

**Network.**
- Input: Linear 2048 → 256 + GELU.
- Then 3 residual dilated Conv1d blocks: kernel 3, dilation 1/2/4, GELU, LayerNorm. Receptive field ±7 frames (300 ms).
- Linear heads on the 256-dim state:
  - the creak head `perc`;
  - the EGG mechanism heads `ipi irr m23 long cq lf0 sup`;
  - `stod`;
  - the VoiceMapping heads `v_sup v_lper v_irr v_alt v_clar v_cpp`;
  - the DeepFry head `d_creak`.

**Word score.**
- Window: a centred 150-frame (3 s) window.
- Score: the mean of the top-3 frame `perc` probabilities inside the word mask. No voicing gate.
- Then the mean over the 3 seeds (F4N2_s1..3 starts).

**Training.** 2000 steps of Adam at 1e-4. Each step has these loss terms:

| Batch | Size | Weight / loss |
|---|---|---|
| human words (round1/3/4/6/9 rows twice as likely) | 32 | 1 |
| agree pseudo-labels | 32 | 0.3 |
| non-speech negatives | 16 | 1 |
| EGG mechanism loss on e5 / svd_h windows | 32 | 0.1 × |
| EGG-labelled words | 8 | 0.25 |
| voice frame targets on Spontal + Knarr clips | 32 | 0.1 × (BCE v_sup + Huber v_lper/v_irr/v_clar/v_cpp + BCE v_alt) + 0.05 × BCE d_creak |

- Training reads a window from the channel-augmented copy with p = 0.5. That copy has mp3/phone/lowpass/noise/reverb.
- Every 250 steps the dev AUC is computed. The best step is kept; step 0 is never kept.

#### 12.2.2 Error profile of Knarr r

**Words.** 517 out-of-sample labelled words:
- the evaluation sample: 317, non-parliament;
- the Swedish test set: 200 creak/modal.

The profile is unweighted. The threshold is 0.5. The scripts are in `imp/`:
- `prof_scores.py`: Knarr r/n/F4N2 word scores, top-frame position, head means;
- `prof_acoustic.py`: pyin F0 (50–450 Hz), frame energy, uncorrected H1–H2, pause after the word, duration;
- `prof_analyse.py` → `prof_analysis.json`.

**Subgroup definitions.**
- Positional = row-final word. The ≥ 0.3 s silence criterion (95th-percentile level − 35 dB) found only 6 words, because the clips' background is too high. So in effect positional = row-final.
- Speaker F0 quartiles = the clip's median F0. The cut points are 120 / 146 / 184 Hz.

| Subgroup | Eval sample: n / creak / AUC / recall / FA | Test: n / creak / AUC / recall / FA |
|---|---|---|
| all | 317 / 83 / 0.852 / 0.48 / 0.056 | 200 / 77 / 0.914 / 0.82 / 0.187 |
| positional (row-final) | 43 / 20 / 0.887 / 0.50 / 0.043 | 96 / 39 / 0.914 / 0.82 / 0.211 |
| non-positional | 274 / 63 / 0.838 / 0.48 / 0.057 | 104 / 38 / 0.913 / 0.82 / 0.167 |
| speaker F0 Q1 (< 120 Hz) | 85 / 26 / **0.744** / 0.46 / **0.136** | 45 / 17 / 0.933 / 0.88 / 0.250 |
| F0 Q2 | 79 / 23 / 0.863 / 0.48 / 0.054 | 51 / 20 / 0.916 / 0.95 / 0.258 |
| F0 Q3 | 85 / 18 / 0.940 / 0.56 / 0.015 | 44 / 18 / 0.942 / 0.67 / 0.077 |
| F0 Q4 | 68 / 16 / 0.876 / 0.44 / 0.019 | 60 / 22 / 0.896 / 0.77 / 0.158 |
| breathy (H1–H2 ≥ Q3 = 6.2 dB) | 71 / 8 / 0.802 / **0.25** / 0.032 | 39 / 9 / 0.948 / 1.00 / 0.100 |
| quiet end (end ≤ −13.6 dB re level) | 68 / 21 / 0.847 / 0.33 / 0.064 | 62 / 21 / **0.841** / 0.76 / 0.268 |
| short (< 0.2 s) | 131 / 23 / 0.837 / **0.35** / 0.046 | 52 / 19 / 0.927 / 0.53 / 0.091 |
| lengthened (s/letter ≥ Q3) | 69 / 24 / 0.882 / 0.63 / 0.022 | 78 / 33 / 0.928 / 0.91 / 0.156 |

Read:
1. **The lowest speaker-F0 quartile is the weak spot of the real distribution.** AUC 0.744, and the false-alarm rate is
   2.5–9 × the other quartiles. This matches the FP class found earlier (low, quiet, lengthened modal words).
2. **Misses are now "mild" creak, not quiet ends.** Median descriptors of the creak words, hits (103) vs misses (57):

   | Descriptor | Hits | Misses |
   |---|---|---|
   | pyin voiced share | 0.41 | 0.74 |
   | voiced share of the last 30 % | 0.00 | 0.71 |
   | word F0 / speaker F0 | 0.91 | 1.00 |
   | H1–H2 | 0.4 dB | 2.9 dB |
   | duration | 0.36 s | 0.21 s |

   So Knarr r finds prototypical fry: aperiodic and low, at the word end. It misses creak in short words that a pitch
   tracker still follows at the speaker's normal F0. Those misses are mild or irregular phonation, not fry. Round 10's
   "mild creak" vs "prototypical fry" split asks exactly this.
3. **False alarms** (36 words) have a quieter end (−12.3 vs −6.6 dB for correct rejections), are longer (0.40 vs
   0.23 s) and are lower (F0 ratio 0.92). That is the known low-quiet-lengthened modal class.
4. Positional vs non-positional differs little: AUC 0.887 vs 0.838 in the eval sample. Positional creak is easier, but
   that is not the main gap.

#### 12.2.3 Models: availability, size, licence (checked 2026-12-10)

| Model | Where | Size | Licence | Use here |
|---|---|---|---|---|
| Qwen-Audio-3.1-Jev-Tiny (`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`) | HF, public, transformers 5.3 custom code | 1.88 GB | CC BY-NC-SA 4.0 (research OK) | P2 zero-shot + LoRA. Noul (probability of a proposition), Choice, Score; 160 ms streaming. Fine-tuning guide in FunASR. |
| Jev-Tiny ONNX INT8 (`ahmadw/...-ONNX-INT8`) | HF | 0.96 GB | CC BY-NC-SA 4.0 | CPU fallback; not needed on the Mac (MPS) |
| Qwen-Audio-3.1-Jev 35B (`FunAudioLLM/Qwen-Audio-3.1-Jev`) | HF | **69.7 GB** (> 20 GB limit) | CC BY-NC-SA 4.0 | **Not downloaded**; would need the user's OK and a big-memory machine |
| Toddler-Jev (`TeenageWorks/Toddler-Jev`) | already on the Mac: `Toddler-Jev` + Qwen2.5-Omni-3B (11 GB) in the HF cache, conda env `jev` | 30 MB LoRA + 11 GB base | Qwen Research License (research/evaluation) | third view (Choice) |
| VoiceQualityVC (`github.com/Hfkml/VQVC`, KTH, Interspeech 2025) | GitHub + release G_VQVC.tar.gz | 438 MB | **no licence file** (all rights reserved by default; a colleague's research code) | not needed until the counterfactual labels exist |

### 12.3 Pre-declared ablations (written before training)

All ablations share these settings:
- start from recipe r: `knarr_train.py r` = n + Round 9, same data, same exclusions;
- 3 seeds, 2000 steps, best dev step (step 0 never kept);
- scored as Knarr r: mean of the 3 seeds; pooling as in r unless the ablation changes it;
- training on the Mac from features.

Names continue knarr_train.py's letters.

- **s: voicing + pitch emphasis** (report stage 3a).
  - r + a new head `d_voice` (DeepFry voicing, BCE against the `d_voice` frame targets the clips already have, weight 0.05).
  - The voicing/pitch terms are up-weighted: 0.3 × (BCE v_sup + Huber v_lper) instead of 0.1 ×.
  - The other voice terms stay at 0.1 ×, and d_creak stays at 0.05.
  - Hypothesis: a stronger speaker-relative pitch + voicing representation separates low-but-periodic modal words (the
    F0 Q1 false alarms) from creak.
- **t: linear-softmax MIL pooling** (stage 3b).
  - Word probability = Σ p_i² / Σ p_i over all frames in the word mask, in place of the mean of the top 3.
  - Used for every word batch in training (human, pseudo, negatives, EGG words), for dev selection and for scoring.
  - Round 8 keeps its ranking score (top-3 logits), so G3 stays comparable.
- **u: mean teacher** (stage 3c). r + a consistency loss on unlabelled windows.
  - *Pool*: the frame-target clips that recipe r already reads. Spontal utterance clips (`knarr/e`) + Knarr word clips
    (Spontal + SR new, 583 speakers): training-side only (reserved/dev rows out). Drawn speaker-balanced: a speaker
    uniformly, then one of its clips, then a random 150-frame window.
  - *Student view*: a new phonation-preserving augmented copy `FEATS_pp.npy.raw`: one condition per clip, seeded by
    crc32(cid + "pp"):
    - gain U(−6, +6) dB, then one of (equal probability):
      - 8 kHz band-limit (resample to 8 kHz and back);
      - mild EQ: low shelf 300 Hz ±3 dB, high shelf 3 kHz ±3 dB, one peak 1–4 kHz ±4 dB Q 1;
      - light noise, white or pink, SNR 20–35 dB;
      - band-limit + light noise.
    - Never pitch shift, time stretch, codec or reverb.
  - *Teacher*: EMA of the student weights (decay 0.999) on the clean copy.
  - *Loss*: W(t) × mean squared difference of the frame `perc` probabilities over the window, 32 windows per step.
    W(t) = exp(−5 (1 − min(1, t/500))²).
  - *Step choice and the saved model*: the teacher (EMA) weights, on the same dev AUC.
- **Combination**: only the ablations that pass the gate individually, trained together as one run. They are judged
  by the same gate against r. If exactly one passes, that one is the candidate.

**The gate** (directive; wording fixed here because r's gate did not say macro or pooled). A candidate must meet all of
these against Knarr r:
- **G1**: on the evaluation sample (non-parliament, 317 words, weighted as `knarr_evalsample.py`), the 95 % paired
  bootstrap interval of the **pooled** AUC difference has its lower end > 0. The bootstrap is 1000 resamples, seed 0,
  words resampled within strata. The **macro** difference point estimate must also be ≥ 0.
- **G2**: Swedish test AUC (`knarr_eval.py`) not lower than r by more than 0.01.
- **G3**: Round 8 within-person AUC ("more" vs "as usual", top-3 logit, `knarr_r8_eval.py`) not lower than r by more
  than 0.01.

Up to 4 comparisons share the same 317 words. No multiplicity correction is applied (as for r). A pass at the margin
is therefore weak evidence, and the report will say so. A passing model becomes the Knarr default only with the user's
yes. The VoXtream3 FT creak labels keep Knarr r unless the user says otherwise.

### 12.4 Pre-declared P2/P3 rules

**Jev-Tiny zero-shot.**
- Crops: the word ± 0.25 s, at least 0.5 s and at most 1.5 s, centred on the word. Mono, 16 kHz, raw audio.
- Two prompts are fixed now:
  - **noul**: "Is the voice in audio_0 creaky (vocal fry: a low, rough, crackling phonation)?"
  - **score**: "How creaky is the voice in audio_0?" with levels ["not creaky", "slightly creaky", "clearly creaky"] →
    expected level.
- The prompt is chosen on the **Round 9 words** (training-side, 191 labelled). The chosen one is then reported on the
  eval sample and the test set. Nothing is chosen on the eval sample.

**Signal rule for the LoRA fine-tune.** The chosen prompt's zero-shot AUC on Round 9 must be ≥ 0.65.
- *Data*: gold absolute creak labels of training-side speakers (ledger_new, rounds 1/3/4/9; Round 6/7 English as extra),
  never the excluded sets.
- *Hold-out*: speaker-grouped 5-fold hold-out for the calibration (Platt).
- *Acceptance as a mining view*: eval-sample AUC ≥ 0.80. It is a view, not a Knarr replacement; nothing is stacked.

**Tri-view mining pool.**
- *Source*: the hi-fi corpora (`vx3/ft/hifi_corpora.txt`, 40), raw entry audio (on the second GPU server, `raw/<c>/<i>.flac`)
  and words (`ft/words/<c>.jsonl`).
- *Exclusions*: section 0, plus nc_* and all words already labelled in rounds 1–9.
- *Stratification*:
  - situation: the corpus's majority situation in `ft/cue_rows/<c>.json`, dialogue vs other;
  - position: entry-final or gap ≥ 0.3 s to the next word = positional;
  - speaker F0 quartile: speaker median F0 from 20 entries per speaker;
  - per-speaker cap 1.5 h; 200–400 h in total.
- *Views*:
  - Knarr r on every word (raw audio, standard rule);
  - Jev-Tiny on candidate words (Knarr r in 0.2–0.8, plus a 20k stratified random sample);
  - Toddler-Jev Choice on the final ~3k candidates.
- *Disagreement*: |Knarr r − calibrated Jev-Tiny| ≥ 0.5, or Knarr r in 0.35–0.65 with the two Jev views disagreeing.

**Amendment, 11:50, before any mining result.** Raw (pre-Sidon) entry audio exists only for the corpora that were
shipped to the second GPU server. So the pool is built from the source recordings directly:
- *Rows*: the `manifest_g2sf` rows that the vx3 layout of each hi-fi corpus uses. Source times; the audio path from the
  row.
- *Spontal is left out of the mining pool.* Its test persons need the person map, and its training-side words are
  already the most used in Knarr.
- *Hour quotas*: casual dialogue 100 h, interview 80, panel 70, monologue/reading 40, sentence lists 10.
  - Rows are drawn speaker round-robin, with a speaker cap of 1.5 h.
- *Views*: Knarr r and Jev-Tiny run on a **stratified sample of 30,000 words** from the pool, not on every word.
  - Within each group: half positional / half non-positional, ≤ 40 words per speaker.
  - Clip: word centre ± 5 s, 16 kHz mono, raw.
  - Clips are cut on the lab server's CPU (nice 15, ≤ 6 processes) into `knarr_imp`.
  - Scoring on the Mac (MPS).
- *Speaker F0*: the median pyin F0 over up to 5 clips per speaker.
- The quartiles, quotas and disagreement rules are unchanged.

**Amendment, 12:20.** Written after the Jev-Tiny zero-shot result (6.2) and before any Toddler-Jev or mining result.

Jev-Tiny fails the signal rule: the best prompt reaches 0.615 on Round 9. So there is **no LoRA fine-tune**, and
Jev-Tiny gets no vote in the mining.

*Toddler-Jev zero-shot*, same crops:
- Choice question: "Listen to the speaker's voice. Is it creaky (vocal fry: a low, rough, crackling phonation)?"
- Options: ["No, normal voice", "Yes, creaky voice"]. Both option orders, P(yes) averaged.
- Same rule: it becomes a view only if its Round 9 AUC is ≥ 0.65.

*Selection for Round 10 if no Jev view passes*, from the 30k-word sample. The strata come from the P0 profile and
committee uncertainty:
- **U** (100): Knarr r in 0.3–0.7, or the 3 seeds straddle 0.5;
- **FA** (70): Knarr r ≥ 0.5 in the lowest speaker-F0 quartile, longest-first;
- **MILD** (70): Knarr r in 0.1–0.3, pyin voiced share ≥ 0.6, duration < 0.3 s;
- **F4N2** (60): Knarr r and F4N2 on opposite sides of 0.5.

The quotas of section 4 still apply. A passing Toddler-Jev adds a stratum **J** (60): |Toddler − Knarr r| ≥ 0.5, taken
from U and MILD.

**Amendment, 13:00. The user approved the full Jev, 2026-12-10 ~12:05 ("yes do that", via the coordinator).** Written
before any 35B result.

- *Model*: download the **original** `FunAudioLLM/Qwen-Audio-3.1-Jev` (bf16, ~70 GB, 22 shard files) to the Mac HF
  cache. Not the MLX-4bit or GGUF conversions. The revision is pinned in 6.2.
- *Loading*: straight onto MPS in bf16. Build the model on the meta device, then load the safetensors shard by shard
  with `assign=True`. Its own loader (CPU, then `.to("mps")`) would peak at ~140 GB. Check free memory first.
- *Test*: the same zero-shot test as Jev-Tiny:
  - same crops, the same two prompts (noul, score) and the same request format (`modeling_jev_decision.prepare_inputs`);
  - the prompt is chosen on Round 9 only, then the eval sample and the Swedish test are scored with it;
  - same rule: Round 9 AUC ≥ 0.65 to become a mining view.
- *Report*: time per clip and peak memory. If it does not load or run on MPS, the reason is reported; no quantized
  fallback without asking.
- If it passes, it is added to Round 10 as stratum **J** (|Jev − Knarr r| ≥ 0.5), as written for Toddler-Jev.

**Amendment, 12:55, before the selection.** Cutting the clips reads whole source recordings from the lab server's `/data`
disk. That disk was at 100 % utilisation and was slowing another job's audio transfer.

So:
- 4 of the 6 cutting shards were paused, then stopped.
- The mining sample is the words of **shards 0 and 1 only**. These are the recordings at positions k::6 of the sorted
  file list, k = 0, 1: a random third of the recordings, about 10k words.
- Strata, quotas and the selection rules are unchanged.

**Round 10 page.**
- *Items*: 300 disagreement words + 30 hidden repeats (10 %). Quotas:
  - positional/non-positional 50/50;
  - each speaker-F0 quartile ≥ 15 %;
  - dialogue ≥ 50 %;
  - ≤ 6 words per speaker, ≤ 25 per corpus.
- *Labels*: modal / mild creak / prototypical fry / artifact (unvoiced, synthetic or channel) / unsure / no speech, plus
  optional span marking (Round 9 interface).
- *Training use* (later, only with a yes): mild + fry = creak, artifact = not creak. (Superseded the same day: the page was rebuilt on the Round 9 label scale; see the Round 10 page paragraph in 12.7.)

### 12.5 Timeline and dependencies

- **P0**: done 2026-12-10 11:00–11:30 (sections 1–2).
- **s, t** (no new data): Mac, start right after this pre-registration.
- **u**: needs `FEATS_pp` (WavLM over ~46 h of clips on MPS).
- **Jev-Tiny zero-shot**: Mac MPS, on the labelled sets.
- **Mining**: the second GPU server after the three DONE lines. The Round 10 page follows.
- The VoXtream3 FT creak labels are built ~2026-12-11 with Knarr r. An ablation that passes before then is reported first.

### 12.6 Results

#### 12.6.1 Ablations s, t, u vs Knarr r

**Runs** (Mac MPS, ~8 min per seed): `imp/run_st.sh`, `imp/run_u.sh` → `runs/{s,t,u}_s{1,2,3}.pt`. Best dev step
and dev AUC per seed:

| Model | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| r | 1000, 0.832 | 1000, 0.858 | 250, 0.849 |
| s | 1000, 0.831 | 1000, 0.859 | 250, 0.848 |
| t | 1500, 0.834 | 1750, 0.850 | 1500, 0.840 |

**Gate** (`imp/run_gate_st.sh`):
- `knarr_evalsample.py` with EVAL_MODELS=rst, EVAL_REF="Knarr r" → `imp/gate_evalsample_st.json`;
- `knarr_eval.py` → `imp/gate_test_st.json`. `runs/test_eval.json` was restored from `.bak_1210`.

| Model | eval macro | eval pooled | Δ macro vs r [95 %] | Δ pooled vs r [95 %] | Swedish test | P / R at 0.5 | "low" scored ≥ 0.5 | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| Knarr r | 0.848 | 0.806 | – | – | 0.897 | 0.66 / 0.43 | 0.18 | – | – |
| s (voicing + pitch) | 0.849 | 0.809 | +0.001 [−0.003, +0.007] | +0.003 [−0.006, +0.015] | 0.897 | 0.66 / 0.43 | 0.18 | **fail** | pass |
| t (linear-softmax MIL) | 0.839 | 0.822 | −0.009 [−0.042, +0.018] | +0.016 [−0.018, +0.057] | 0.890 | 0.63 / **0.50** | 0.27 | **fail** | pass (−0.007) |

Per group (spontal / sr_new / spanarna / other):
- r: .922 / .817 / .853 / .801
- s: .921 / .821 / .853 / .804
- t: .908 / .818 / .808 / .821

Read:
- **s does nothing measurable.** Knarr already had the voicing and speaker-relative pitch heads, and stronger weights
  plus DeepFry voicing do not move the scores. The dev curves and eval figures are within ±0.003 of r.
- **t trades precision for recall.** Linear-softmax pooling raises recall at 0.5 from 0.43 to 0.50 (pooled AUC
  +0.016). But it raises false alarms on "low, not creak" words (0.18 → 0.27) and loses on Spontal and Spanarna. It is
  not a better ranker (macro −0.009).
- Neither passes G1. G3 (Round 8) is in the combined R8 run after u.

**u (mean teacher).**
- Run: `imp/run_u.sh`.
- Pool: 19,964 clips of 500 speakers (`knarr/e` + `knarr`, both with `FEATS_pp.npy.raw` from `imp/knarr_pp.py`).
  Conditions: eq 2,577 / band8k 2,704 / noise 2,609 / band8k+noise 2,659 of the 10,549 Knarr clips (12,808 e clips
  likewise). Extraction took ~20 min on MPS.
- Dev, teacher weights: seeds 0.826 / 0.851 / 0.840 (steps 2000 / 2000 / 1250), slightly under r.
- Gate (`imp/run_gate_u.sh` → `imp/gate_evalsample_u.json`, `imp/gate_test_u.json`):
  - eval macro 0.839, pooled 0.809;
  - Δ macro −0.009 [−0.028, +0.008], Δ pooled +0.003 [−0.024, +0.037];
  - per group .916 / .805 / .830 / .806;
  - P/R at 0.5 0.66 / 0.43;
  - Swedish test **0.885 (−0.012)**.
- **Fails G1 and G2.**

**G3, Round 8** (`knarr_r8_eval.py` → `imp/gate_r8.json`; `runs/r8_eval.json` restored). Within-person "more" vs
"as usual", top-3 logit:

| Model | "more" | per seed |
|---|---|---|
| r | 0.807 | .794 / .796 / .802 |
| s | 0.806 | |
| t | 0.816 | .797 / .806 / .814 |
| u | 0.806 | |

All pass G3. On the top-3 *probability*, t drops to 0.778 (r 0.805): its pooled probability saturates differently.

**Verdict: no ablation passes the gate, so there is no combination run. Knarr r stays the default.** The VoXtream3 FT
creak labels keep Knarr r.

The report's student-side upgrades (voicing/pitch heads, MIL pooling, mean teacher) are all neutral or worse on the
real-distribution sample. This agrees with 2026-11-29: Knarr is limited by labels and by the definition at the
low/creak boundary, not by architecture or unlabelled data.

#### 12.6.2 Jev views, zero-shot (Mac MPS)

**Jev-Tiny.** Setup:
- script `jevtiny_creak.py`; venv `tiny_venv`: Python 3.12, torch 2.9, transformers 5.3.0;
- model `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` @ f4175255, float32 on MPS;
- the checkpoint's loader accepts only CPU or one CUDA GPU, so the model is loaded on CPU, then `.to("mps")`;
- the prompt is built exactly as `modeling_jev_decision.prepare_inputs`;
- output `imp/jevtiny_zs.jsonl` + `.auc.json`.

| Set | n / creak | noul AUC | score AUC |
|---|---|---|---|
| Round 9 (selection set) | 182 / 81 | 0.571 | **0.615** (chosen) |
| eval sample | 317 / 83 | 0.557 | 0.591 |
| Swedish test | 200 / 77 | 0.561 | 0.570 |

The best prompt reaches 0.615 on Round 9, below the pre-declared 0.65. **No LoRA fine-tune; Jev-Tiny gets no vote in
mining.** For comparison, Knarr r is at 0.85–0.91 on the same sets. The judge hears something, but not creak as the
user hears it.

**Toddler-Jev.** Setup:
- script `toddler_creak.py`, conda env `jev`, MPS;
- both option orders averaged;
- output `imp/toddler_zs.jsonl`.

Result: Round 9 AUC **0.458**, with mean P(yes) = 0.005. It answers "No, normal voice" to everything and fails the
rule. Eval sample 0.502, test 0.438, and no order flips: the answer does not depend on the audio.

So neither Jev model can be a creak view without training. The Round 10 selection uses the fallback strata (amendment
12:20).

**Jev 35B (full Qwen-Audio-3.1-Jev).** Approved by the user 12:05; pre-declared in amendment 13:00.

Setup:
- model `FunAudioLLM/Qwen-Audio-3.1-Jev`, **revision be16029396113b809b8ca5212b7851152f67fda4** (lastModified
  2026-12-07): 22 bf16 shards, Qwen3.5-MoE text model (40 layers, 256 experts, 8 active);
- script `jev35_creak.py`, chain `jev35_chain.sh`, log `jev35_zs.log`;
- output `imp/jev35_zs.jsonl` + `.auc.json`.

Loading, straight onto MPS in bf16:
- parameters are created on the meta device (`accelerate.init_empty_weights(include_buffers=False)` + `no_init_weights`),
  so buffers such as the text rotary `inv_freq` are still built for real, in fp32;
- every safetensors file is read onto MPS and assigned with `load_state_dict(strict=False, assign=True)`;
- buffers are then moved to MPS;
- the run stops if any key is missing, unexpected or not on MPS.

Load: 56 s (32 s warm), **69.7 GB MPS driver memory**, every key loaded. System memory free fell from 72 % to 48 %.

Loader check (`jev35_creak.py --check-tiny 40`):
- Jev-Tiny through the same path in bf16 against the earlier fp32 run, on 40 Round 9 clips: Pearson 0.9995 (noul) and
  0.997 (score), max |Δ| 0.027 / 0.013;
- 0.20 s per forward for Tiny.
- This does not test the MoE part: Jev-Tiny's text model is dense.

**MoE dispatch.**
- *Problem*: transformers' eager expert loop needs two device syncs per hit expert per layer, which made a 35B forward
  12–17 s on MPS. The first 15 Round 9 clips were scored that way. `grouped_mm` cannot run on MPS: `torch.histc` has
  no int kernel there.
- *Rewrite*: `mps_moe.py` sorts the token–expert pairs by expert once and reads the per-expert counts with one sync
  per layer. It replaces only the routed-experts module: router softmax, top-8, renormalisation, shared expert and its
  sigmoid gate are unchanged transformers code. It is registered under the name `grouped_mm`, because transformers
  only accepts its own names.
- *v1* (first version) summed a token's 8 weighted expert outputs in one `index_add_` with duplicate indices.
- *v2* (used for all reported rows) casts each weighted output to bf16 and adds them in ascending expert order. That is
  exactly the arithmetic of eager's per-expert `index_add_` into a bf16 zero tensor.

**Real-weight check** (`jev35_check.py` → `imp/jev35_check.json`):
- Setup: clips N009 and N001 (noul prompt) and N005 (score prompt); eager, v1 and v2, each run twice.
- Captured: the top-8 expert ids per token per layer, the layer-0 MoE block output, the final-norm hidden states and
  the decision logits.
- Layer-0 experts on identical inputs: eager vs v2 **0.0**; eager vs v1 0.00098 at outputs up to 0.197, i.e. 1 bf16
  ulp.

| Clip | eager | eager, earlier process | v2 | v1 |
|---|---|---|---|---|
| N009 P(noul) | 0.3346 | 0.3346 | **0.3346** | 0.6325 |
| N001 P(noul) | 0.6451 | 0.6451 | **0.6451** | 0.4908 |
| N005 E[score] | 1.2877 | 1.2877 | **1.2877** | 1.4362 |

- **Run to run**: every path is deterministic. The same clip twice gives a logit difference of 0.0, identical top-8
  sets in all layers, and identical hidden states. Eager also reproduces the earlier process's stored values exactly.
- **eager vs v2**: bit-identical on all three clips. Logit diff 0.0, layer-0 MoE output diff 0.0, final hidden diff
  0.0, top-8 identical in all 40 layers.
- **eager vs v1**: the layer-0 MoE output differs by 1–2 ulps (0.001–0.002 at outputs up to 4.7). From layer 1 on, the
  top-8 sets differ for 32–33 % of token-layers, in 39 of 40 layers. The final hidden states differ by up to 10.4 (of
  max 46), and the decision logit by up to 1.23.

So v1's error was a rounding-order difference that this model's routing amplifies, and v2 removes it. The 37 rows v1
had scored are discarded (kept in `imp/jev35_zs_v1_rows.jsonl`) and rescored with v2. The 15 eager rows stand.

A side finding: this 35B's bf16 output depends strongly on the summation order of its expert outputs. Its numbers are
reproducible for one implementation, not robust.

Speed with v2: **~2.0 s per forward**, against 12–17 s for eager.

**Result (Jev 35B, zero-shot)** — `imp/jev35_zs.auc.json`.

| Set | n / creak | noul AUC | score AUC |
|---|---|---|---|
| Round 9 (selection set) | 182 / 81 | **0.643** (chosen) | 0.506 |
| eval sample | 317 / 83 | 0.633 | – |
| Swedish test | 200 / 77 | 0.596 | – |

**Rule (Round 9 AUC ≥ 0.65): fails, at 0.643.** The 35B is not a mining view, and Round 10 keeps the fallback strata.

What it hears:
- noul is mostly creak vs modal: AUC 0.647 against modal, 0.578 against "low".
- Mean P(creak) is 0.29 for creak vs 0.18 for the rest (eval), and 0.38 vs 0.26 (test).
- The score prompt carries no signal (0.506): E[score] stays at 1.50 ± 0.11 for every clip.
- Compared with Jev-Tiny (best 0.615), the 35B is a little better and still far below Knarr r (0.85–0.91 on the same
  sets).

Cost on the Mac (M5 Max, 128 GB):
- 851 forwards, median **1.79 s** and mean 1.92 s per forward (one forward per clip and prompt), against 12–17 s with
  transformers' eager experts;
- **peak 69.9 GB** MPS driver memory; system memory free went from 72 % to 48 % while loaded.
- The full run took ~30 min on top of the load (32–56 s).

Nothing was quantized, and the pinned revision was used throughout.

#### 12.6.3 Mining pool and the Round 10 page

**Pool.** Shards 0 and 1 (amendment 12:55) give **10,024 words from 1,399 speakers in 34 corpora**. The words are cut
as 10 s clips, scored by Knarr r (3 seeds) and F4N2, and get pyin features.

| Measure | Value |
|---|---|
| Knarr r ≥ 0.5 | 30.7 % |
| row-final words | 43 % |
| other words | 18 % |
| F4N2 ≥ 0.5 | 27.8 % |
| r / F4N2 disagree | 9.7 % |

By group: dialogue 27 %, panel 31 %, interview 33 %, read 34 %, sentences 35 %.

Speaker-F0 quartile cuts, over the words: 111 / 138 / 178 Hz.

**Selection** (`round10/r10_select.py` → `select_report.json`).

| Stratum | Available | Taken |
|---|---|---|
| FA | 1,094 | 70 |
| MILD | 268 | 70 |
| F4N2 | 951 | 60 |
| U | 1,186 | 100 |

The 300 words:
- 150 row-final;
- by group: dialogue 98, interview 70, panel 63, read 49, sentences 20;
- speaker-F0 quartile Q1 160, Q2 66, Q3 43, Q4 31;
- 211 speakers, 26 corpora, ≤ 25 per corpus (fordom, oskyddat and filosofiska at the cap).

There are 30 hidden repeats, so 330 items (K001–K330). The key, with strata and scores, is in `round10/key.json` and is
never on the page.

**Page.**
- Clips: word centre ±2 s at −20 dBFS speech RMS, MP3 48k, in 3 item files of 3.7 MB each.
- The page shows 6 transcript words on each side of the word.
- Labels: modal / low / mild / fry / artifact / unsure / no speech, plus optional spans.
- Storage: db `labels/<code>` = {code, label, spans, at}.

Mock test (`mock_test.py`: headless Chrome, frozen docs, echoes 400 ms late with the old state): t1–t4 **PASS**.
- t1: "fry" survives a stale "mild" echo.
- t2: a span is saved, and the doc is frozen.
- t3: the progress line counts.
- t4: an external doc appears.

**Published as a private labelling page** (db + user declared). Fix on the way: `select.py` shadowed the stdlib `select` module when `build_page.py` imported
`subprocess`, so it was renamed `r10_select.py`.

### 12.7 Decisions (2026-12-10)

1. Round 10: **yes, retrain** with the Round 10 labels once they are in (the plan said mild + fry = creak, artifact = not creak; when the page was rebuilt on the Round 9 scale the rule became creaky = creak, not creaky and low = not creak, see below), same gate
   G1-G3 against Knarr r; a model that passes still needs a yes before it becomes the default.
2. C1 counterfactual page: **the user never labelled it**; C1 is dropped (nothing lost).
3. t (MIL pooling): **dropped**; code and numbers stay in this report.
4. Disk: the large Jev 35B cache and the unused pool clips were deleted after the round.
5. Jev as a creak view: not pursued (12.6.2).

**Round 10 page.** The labelling page was rebuilt the same day to use the Round 7/9 inspection view (zoomable waveform with REAPER pulse marks, wideband/narrowband spectrogram, pitch with the speaker's median and 0.75× / 0.55× lines, period per cycle with >20 % jumps marked, half-speed playback, span marking) and the Round 9 label scale: creaky / not creaky / low, not creak / unsure / no speech or wrong word / room echo. Training use as in Round 9: creaky = creak; not creaky and low = not creak; the rest left out. 330 items (K001–K330), speech at −20 dBFS RMS per item.

## 13. Code review of 2026-12-20

An independent read-only review of the Knarr training and evaluation code (the analysis code) and of the TTS creak labeller that applies Knarr to the speech-synthesis corpora (`ft_creak.py`). CONFIRMED = checked against the code or data; PLAUSIBLE = the reasoning holds but the effect was not measured. No AUC inflation was found; the points below are for the next retrain (the Round 10 retrain, 12.7). Decision on the creak test words (2026-12-21): the rule that test words are never trained on covers their **creak labels** only; their audio may stay in speech-synthesis training, with the creak label zeroed.

### 13.0 Summary

No bug was found in the core path: frame/word alignment, feature normalisation, the export and the package scorer
all match the trainer (section 8 lists what was checked and passed). The problems are in the evaluation data, in the
model selection, and in how the TTS turns Knarr scores into the 3-step creak label.

| # | Finding | Kind | Status | Fix needs |
|---|---|---|---|---|
| 1 | SR interview words in both evaluation sets are not speaker-held-out: same recordings as training rows, and recurring hosts under per-file ids | data issue (leak) | CONFIRMED | free to measure; Knarr retrain to remove |
| 2 | In the TTS 3-step creak label, pmin decides for 85 % of speakers; "+2 much more" is 1.8x as common as "+1 more" and marks low-creak speakers, not stronger creak. The usual / more split itself is as good as the alternatives | data issue (labels) | CONFIRMED on production statistics; Round 8 part PLAUSIBLE | free to re-derive; TTS relabel + VX3 fine-tune to apply |
| 3 | Only 124 of 293 dev words are Swedish, dev creak words are scored on a label-dependent interval, and the step choice is probably noise | improvement | composition and interval CONFIRMED; "noise" PLAUSIBLE | Knarr retrain |
| 4 | The deciding evaluation sample is small: pooled AUC = 118 words, word-level bootstrap, 75 % self-agreement | improvement (method) | CONFIRMED | free |
| 5 | The user's round labels (rounds 3, 4, 6, 9) are never channel-augmented; pseudo-labels are | improvement | CONFIRMED | Knarr retrain |
| 6 | The Swedish test set is no longer "run once": it has been scored for every ablation and is gate G2 | method note | CONFIRMED | free |
| 7 | Label handling on the Knarr side: pseudo-labels are 38 % creak against 23 % real prevalence; small duplicates | data note | CONFIRMED | Knarr retrain (optional) |
| 8 | Smaller points (speaker statistics per corpus, coverage of the test-speaker guard in ft_creak, word-length trend, per-word scores not saved) | minor | mixed | mostly free |

### 13.1 SR interview words are not speaker-held-out (data issue, CONFIRMED)

**Where.** The held-out rule lives in two places:
- `K/knarr_train.py:227-231` (`reserved_rows`): drops Spontal SPLIT_V4 TEST channels and their persons. Spontal only.
- The test-set and evaluation-sample speakers are kept out of the training rows by speaker id when the rows are
  built (`knarr_data.py` on the lab server; checked here on its output `K/knarr/*/rows.jsonl`).

**What is wrong.** In the SR interview corpora (`sr_new`) one person has several ids. A named guest is
`g_<name>`; every other voice is `<recording>:A/B/C`, a new id per recording. Hosts recur across episodes,
so a host is a different "speaker" in every file. An
id comparison cannot keep them out.

**Evidence.**
- By id the sets look clean: 0 training rows share a `spk` or `person` with the test set or the evaluation sample
  (`leak.py`). Spontal is clean by person too: the 14 test persons and 6 evaluation persons have no training row on
  any channel (`leak2.py`, persons from `round8_src/speakers.csv`).
- By recording they are not: **76 of 76** `sr_new` test words and **80 of 80** `sr_new` evaluation-sample words come
  from recordings that also have training rows (`agree` pseudo-labels, and human rows of round 1, 3, 4, 9). For 39
  evaluation words the recording has human-labelled training rows.
- 43 of the 76 test words and 57 of the 84 labelled evaluation words (with repeats) are on per-file letter ids.
- Voice match (`host.py`, the stored 192-dim profiles in `corpora/SR_corpus/voices/profiles.npz`):
  different people in one recording have cosine <= 0.49 (20 pairs). **8 of the 10 letter-id test speakers with a
  profile match a training id in another recording at cosine 0.97-0.99.** Above 0.48: 9 speakers covering 30 test
  words, and 9 speakers covering 37 evaluation-sample words. So about 40 % of the `sr_new` words in each set are
  spoken by a person Knarr was trained on.
- For 1 test word and 3 evaluation words (4 clips) the +-5 s training clip contains the evaluated word itself (for
  example training clip K08439 and test word W198, 4.5 s apart in the same file).
- Stored Knarr v2 scores on the evaluation sample: non-Spontal words in shared recordings AUC 0.829 (n 92), in
  unshared recordings 0.764 (n 145). This is confounded with corpus, so it is only a direction.
- **Against an inflation:** F4N2 saw no SR data at all. Knarr r's gain over F4N2 per evaluation group is spontal
  +0.034, `sr_new` +0.041, other +0.048, spanarna +0.103 (`imp/gate_evalsample_st.json`). The leaked group does not
  gain more than the clean ones. So the leak is real in structure, but no inflation of the AUC is shown.
- Round 10 pool (`K/imp/round10/key.json`, 330 words): 0 words in a test-set recording, 1 in an evaluation-sample
  recording, 0 shared speaker ids. Host voices in it were not checked.

**Why it matters.** `sr_new` is one of the four groups of the macro AUC (gate G1) and 76 of 274 words of the Swedish
test (gate G2). Absolute figures there may be too high; the amount is unknown and may be small (see the counter-evidence). Model comparisons are less affected, since
all Knarr versions share the leak, but a candidate that adds SR rows (Round 9 has them; Round 10 may) gains on this
group for the wrong reason.

**Fix.**
- Free: add a flag per evaluation word ("recording has training rows", "voice matches a training id") and report the
  gate with and without the flagged words. This needs per-word scores, which the evaluation scripts do not save
  (see 8.4).
- Knarr retrain: when rows are built, exclude by recording (audio file) for `sr`/`sr_new`, and exclude the host
  voice clusters, not only the ids. Then retrain and re-evaluate.

### 13.2 The TTS creak step is mostly an absolute threshold (data issue)

**Where.** `vx3/ft_creak.py:50-60`:

```
q = np.clip(np.array(ps), 1e-6, 1 - 1e-6); lg = np.log(q / (1 - q)); stat[spk] = (lg.mean(), lg.std() + 1e-9, ...)
...
st = 2 if (z >= a.t2 and p >= a.pmin) else 1 if (z >= a.t1 and p >= a.pmin) else 0
```

with t1 0.7, t2 1.6, pmin 0.6. The scale and the thresholds are the user's decision of 2026-12-10
(VOXTREAM3_2026-12-09.md, rows 10:40 and 11:10). That row also says the thresholds were to be "checked on David and
the Spontal speakers once their Knarr scores exist", because Round 8's statistics came from a creak-enriched sample.
This section is that check, on all 41 labelled corpora.

**What is wrong.** The logit of the word score is not bell-shaped within a speaker: most words sit near 0.001-0.01
and creaky words near 1. The speaker's mean is low and the spread is wide, so the z thresholds land below pmin for
most speakers and pmin alone decides.

**Evidence, production files (CONFIRMED;** `ftstat.py` on `ft/creak`, `ft/knarr`, `ft/words`; 13,452,128 labelled
words, 4,491 speaker-corpus pairs; my re-computation reproduces the stored labels at > 99.9 % per speaker**).**
- "+2 much more": 949,918 words. "+1 more": 539,647 words. In 3,577 of 4,491 speakers +2 is more common than +1.
  The user's own Round 8 ratings are the opposite: +1 499 words, +2 93 words.
- For 3,826 speakers (85 %) the score at z = 0.7 is below 0.6, so pmin, not the speaker, decides "+1".
- For 1,982 speakers (44 %) the score at z = 1.6 is also below 0.6. Every word with p >= 0.6 becomes "+2" and
  "+1" is empty. For the median speaker the +1 share is 1.1 % and the +2 share 7.7 %.
- For habitual creakers it goes the other way: the 12 highest speakers (mean p 0.65-0.80) have "+1" on 30-36 % of
  their words and almost no "+2" (96 speakers have none). 140,470 words with p >= 0.6 stay "usual", which is the
  intended relative effect.
- 1,095,227 words have z >= 0.7 but p < 0.6: relatively creakier words of low-creak speakers that the rule cannot mark.
- So "+2" mostly means "any detected creak in a speaker who rarely creaks" and "+1" mostly means "detected creak in
  a speaker who often creaks". The step carries the speaker's habit more than the strength of the creak.

**Evidence, Round 8 (PLAUSIBLE:** cached Knarr n scores `K/runs/r8_knarr_n.npz`, speaker statistics from the rated
words, and thresholds that were fitted on these same words**).**
- The usual / more split is fine. The rule flags 24.1 % of the words: precision 0.46, recall 0.56 against the user's
  "more". At the same flagged share a within-speaker percentile gives 0.46 / 0.55, rel_z without pmin 0.46 / 0.55, and
  one absolute threshold 0.43 / 0.51. No alternative is better here. (The 12-10 row reported precision 0.43, recall
  0.56 leave-one-person-out.)
- "+2 vs +1" among the user's "more" words: AUC 0.56 for the step, 0.51-0.53 for every Knarr readout (score, top-3
  logit, amount). Knarr cannot tell "much more" from "more" (the 12-10 row had Joe alone at 0.60).
- Per speaker the rule gives "+2" where the user gave none: Danica 15 (user 0), SPK095 17 (0), SPK117 10 (0),
  Bodström 44 (2). It gives no "+2" to the habitual creakers (Calle Norlén, Åkesson, KG Hammar, Siemiatkowski,
  Ernst-Hugo), and flags 33 % of Siemiatkowski's words against the user's 8 %.

**What it costs today.** The creak test of 2026-12-12 (VOXTREAM3 row 05:20) found the control ordered
2 < unknown < 3 < 4 for all 8 voices, measured with Knarr itself, and the game sends level 4. So the knob works. What
is at risk is the meaning of 3 against 4: the model learned level 4 mostly from speakers who rarely creak and level 3
mostly from speakers who often creak. I found no record that the planned check of the thresholds on the production
speakers was done.

**Fix.**
- Free: decide what +2 should mean. Two candidates: (a) two steps only (usual / more), since no Knarr readout
  separates the user's +1 from +2; (b) both steps from the within-speaker percentile (for example top 10 % and top
  3 % of the speaker's gated words, with a floor on p), so every speaker has both steps. Round 8 cannot rank (a)
  against (b): only Joe has enough +2.
- TTS relabel + VX3 fine-tune: applying a new label needs `ft_creak.py` rerun, new tokens and a fine-tune. The
  per-voice creak strength in the game was tuned on the present labels and would need a new look.

### 13.3 The dev set and the step choice (improvement; composition CONFIRMED, "noise" PLAUSIBLE)

**Where.** `K/knarr_train.py:422` (dev rows), `:426-427` and `:460-467` (best step by dev AUC, 8 candidates).

**Evidence** (`devchk.py`, Knarr r scored on CPU from the stored features).
- Dev = 293 words: 124 Swedish (48 creak), 116 EARS (English read speech), 31 English round 6, 22 DanPASS. The
  docstring and the plan call it "the Swedish dev AUC".
- Bootstrap SD of one seed's dev AUC: 0.0235. The whole range over steps 250-2000 inside a seed is 0.011-0.015
  (`runs/r_s*.json`), and the chosen steps were 1000, 1000 and 250. The steps are compared on the same words, so their
  differences are less noisy than 0.0235; only the best step is saved, so I could not test the differences. That
  the choice is noise is therefore PLAUSIBLE, not shown.
- Label-dependent interval: every creak-labelled dev row of rounds 4, 6 and 9 (9 + 16 + 6 = 31 of the 111 dev creak
  words) is scored on the user's marked creaky stretch (`ws`/`we` differ from `word_ws`/`word_we`), while modal rows
  are scored on the whole word. At inference Knarr always gets the whole word. The dev AUC on these rows is easier
  than the real task.
- 1 dev word is itself a trained word (round 6, same label), and 21 dev words lie inside the +-5 s clip of a
  trained word.
- Per group, Knarr r ensemble: Swedish 0.839, EARS 0.867, DanPASS 1.000, English round 6 0.588 (31 words; per seed
  0.45-0.74, so this logged `en_dev_auc` says nothing).
- 16 of the 116 EARS dev words are from speakers in the F4N2 ledger that is trained on every step, and the dev
  persons have 4,472 pseudo-label and frame-target training rows. The dev set is not speaker-disjoint either.

**Fix (Knarr retrain).** Drop the step choice: train a fixed number of steps and average the last checkpoints (or
keep the last step), so the three seeds differ only by seed. Or choose on Swedish dev words only. The expected gain is
unknown; the likely gain is less seed-to-seed variance, which also makes later ablations easier to judge. Score dev
rows on `word_ws`/`word_we`. 12 minutes
for 3 seeds on the Mac.

### 13.4 The deciding evaluation sample is small (method, CONFIRMED)

**Where.** `K/knarr_evalsample.py:44-46` (weights), `:97-109` (bootstrap).

**Evidence.**
- 317 words, 83 creak, 127 speaker ids. Hidden repeats: 16, the user agrees with himself on 12 (0.75).
- Pooled AUC: the "other" group has 90.7 % of the weight (pool 982,260 over 118 words; one "other" word weighs as much
  as 39 Spontal words). Pooled AUC is the AUC of 118 words with 26 creak, from 88 speakers.
- The bootstrap resamples words within strata, not speakers (the test-set bootstrap in `knarr_boot_r.py:16` has a
  speaker version; this one does not). 16 speakers have 5-8 words each (116 words), so the intervals are somewhat
  too narrow.
- What the gate has decided so far: r vs n macro +0.007 [-0.005, +0.019], pooled +0.016 [+0.001, +0.034]
  (`runs/evalsample.json`); r vs v2 macro +0.020 [-0.009, +0.054], pooled +0.034 [-0.018, +0.090]. r became the
  default on the pooled interval, which rests on those 118 words.
- On the 2026-12-10 ablations: I do not think s or u were judged wrongly (both within +-0.01 everywhere). **t** is
  "not shown", not "shown worse": pooled +0.016 [-0.018, +0.057] is the same point gain that promoted r over n,
  Round 8 top-3 logit is the best of all (0.816 vs 0.807), recall at 0.5 rises 0.43 -> 0.50; against it, macro
  -0.009 and "low" false alarms 0.18 -> 0.27 (11 words, so 2 vs 3 words). The verdict "dropped" is defensible under the
  pre-declared gate. The width of the interval depends on how much two models' scores differ: s, which barely moves
  the scores, has +-0.005 to +-0.015; t, which changes the pooling, has +-0.03 to +-0.04. A change that moves many
  scores needs a larger sample to pass. I am not proposing to rerun t.
- Operating point: at 0.5 Knarr r has precision 0.66 and recall 0.42 on this sample; weighted creak prevalence is
  22.6 % and Knarr flags 14.5 %. Anyone using 0.5 as "creak" (the TTS pmin is 0.6) gets under half of the creak the
  user hears.

**Fix (free).** Add a speaker-level bootstrap. Report the gate also without the leaked SR words (13.1). Save the
per-word scores. The Round 10 labels (330 words) are the natural way to enlarge the evaluation side: consider holding
out a speaker-disjoint part of Round 10 for evaluation instead of training on all of it. That choice is the user's.

### 13.5 Round labels are never augmented (improvement, CONFIRMED)

**Where.** `K/knarr_train.py:116`: `A_list.append(memmap(FEATS_aug) if exists else X)`. `knarr/r3`, `r4`, `r6`,
`r9` and `egg` have no `FEATS_aug.npy.raw` (checked), so their windows are always read clean.

**Evidence.** Of the human Swedish/English round rows, only round 1 and ledger_new (309 rows) can be read from the
degraded copy. Rounds 3, 4, 6 and 9 (673 rows, the hard cases chosen by disagreement) are always clean, while the
20,359 pseudo-label rows are degraded half the time. Under mp3, phone band and noise the model therefore learns
mostly from pseudo-labels. The docstring says so for round 3 ("no augmented copy, so read clean"); it was not fixed
for later rounds.

**Fix (Knarr retrain).** `knarr_aug.py <dir>` for r3, r4, r6, r9 (and the Round 10 dir): a few minutes of feature
extraction each. Expected effect: small, on the radio/podcast groups; unknown size.

### 13.6 The test set is no longer a single final evaluation (method note, CONFIRMED)

`K/knarr_eval.py:1-2` says "Run once, after all training runs have ended; nothing is chosen from it". It has been
run for every ablation a-u (`runs/test_eval_a-g.json` ... `test_eval_r.log`, `imp/gate_test_*.json`) and is gate G2.
With the SR leak of section 1 on 76 of its 274 words, treat its absolute AUC (0.897) as optimistic. No code change;
keep it as a guard only, as now.

### 13.7 Label handling on the Knarr side (data note, CONFIRMED)

How labels meet in recipe r (`K/knarr_train.py:408-411`; counts from `devchk.py` and a row-overlap script):
- Human batch (32 per step, weight 1): 724 F4N2 ledger and DanPASS items (252 creak) + 124 ledger_new + the round
  rows twice (round 1: 184, 3: 145, 4: 130, 6: 237, 9: 161). 39 % creak overall. Sampling is uniform over this list;
  there is no balancing by class or speaker.
- Pseudo batch (32 per step, weight 0.3): 20,359 `agree` rows, **38.1 % creak**. The weighted creak prevalence in the
  evaluation sample is 22.6 %. The pseudo-labels are the words where F4N2 and the voice view agree, so they are
  the easy cases, and they push the prior up. With AUC as the measure this does not show; it matters for anyone using
  a fixed threshold.
- "low, not creak" trains as modal (round 9: 6 rows). Creak words with marked stretches train on the stretch
  (round 4: 69 of 70 creak rows, round 6: 99 of 99, round 9: 75 of 75), modal words on the whole word. In
  training this is the design; at inference the interval is always the word.
- Conflicts: 2 human words are also pseudo words, same label. 7 round-4 words are in twice, 1 with opposite labels.
  Negligible.
- Speaker-relative labels: the Round 8 ratings (relative to the speaker) are not in recipe r; r trains only on
  absolute creak / modal. The ranking recipe p exists and was not adopted.

**Fix (optional, Knarr retrain).** Draw the pseudo batch at the real prevalence, or balance it per speaker. Unknown gain.

### 13.8 Smaller points

1. **Speaker statistics per corpus** (`vx3/ft_creak.py:38-52`, CONFIRMED). The baseline is per
   speaker *and corpus*. 49 speakers are in more than one corpus; their mean logit differs between corpora by 0.32
   (median), up to 1.83. The same voice gets different step thresholds per corpus. Fix with any relabel (13.2).
2. **Coverage of the test-speaker guard in the TTS labels** (`ft_creak.py:21-22, 43`, CONFIRMED). The guard sets
   creak to unknown for speakers of the creak test set, by id. It matches Spontal only (117 of 1,417 Spontal entries,
   13 channels; 0 in every other of the 41 corpora). The `sr_new` test speakers are not in the hi-fi corpora under
   their test ids, but the recurring hosts of 13.1 are in `sr` and `lordag` under other ids, so their words do
   get creak labels. If the guard matters, it needs the host voice clusters too.
3. **Word length** (PLAUSIBLE). Top-3 pooling gives longer words more chances. Among modal Swedish dev words the
   score rises with duration (Spearman 0.28, about 76 words). The plan of 11-29 found duration does not explain the
   high-bin false alarms, and t (the pooling fix) was dropped, so this is only a note.
4. **Per-word scores are not saved** (`K/knarr_evalsample.py:110`, `K/knarr_eval.py:80`). Every post-hoc question
   (sections 1 and 4) needs the WavLM pass again. Saving `S` beside the JSON is one line. Free.
5. **English dev AUC** is logged from 31 words (13.3); it should not be read.
6. `knarr/detector.py:34-36`: the class docstring still says the default "knarr" is Knarr v2.

### 13.9 Checked and found correct

- **Frame and word alignment.** `fr(t)`, the centred 150-frame window and the word mask are the same code in the
  trainer (`knarr_train.py:342-353`), in F4N2's recipe (`mc_train.py:83-131`) and in the package
  (`knarr/model.py`, `word_window`, `topk_pool`). Padding is zeros before normalisation in all three.
- **Normalisation.** mu / sd come from the F4N2 checkpoint in training (`knarr_train.py:366`) and are exported per
  seed (`export_knarr_r.py:16`). Package vs trainer on 198 dev words: Pearson 0.999999, max difference 0.006
  (`runs/parity_r.json`). Whole-file CUDA scoring vs 10 s clips on the Mac: for F4N2, correlation 0.997, 99.7 % on
  the same side of 0.5 (`knarr/check.json`); for Knarr n on the 182 Round 9 words, correlation 0.974, 95 % on the same
  side (`knarr/r9/check.json`). Round 9 words were chosen near the boundary, so more flips are expected there.
- **Export.** The sha256 of `runs/r_s1..3.pt` equals `source_checkpoints` in
  `knarr/weights/MANIFEST_knarr.json` (best steps 1000, 1000, 250), and `knarr_r.npz` matches its
  `npz_sha256`. The install on the second GPU server, where `ft_knarr.py` ran, could not be checked from here.
- `knarr_train.py:86` and `:102` load the split manifest `S`; `load_human` never uses it. F4N2's own `load_human`
  uses it only to attach a fold number, so no filter was lost.
- **Feature files.** For `.`, e, r3, r4, egg, r6, r9, r8: the index is contiguous and the file sizes equal
  frames x 4096, for the clean and the augmented copies (the 12-02 truncation fix holds).
- **Augmentation alignment.** mp3 through ffmpeg adds no delay (a click at sample 8000 and 20000 comes back at 8000
  and 20000 for 24, 48 and 96 kbit/s). Augmentation is training-only (`SRC` vs `SRC_T`, `knarr_train.py:382`).
- **F4N2-side leakage.** No test or evaluation word is in a file of the F4N2 human ledger or of the non-speech
  negatives; the ledger has no Spontal.
- **Score rounding.** `ft_knarr.py:25` stores 4 decimals. Only 2,697 of 13.45 M step labels change if the logit is
  clipped at the rounding resolution instead of 1e-6. No issue.
- **Token mapping.** `ft_tokens.py:30-53` maps `(row, word index)` consistently with `ft_words.py`; entries without
  scores keep 0.
- **Sidon audio.** Knarr scores the Sidon entry audio (`ft_knarr.py:4, 18`), a domain it was never trained or
  labelled on. This was measured and decided on 2026-12-10 (Sidon keeps 69-83 % of raw-creak words; AUC after Sidon
  0.836 vs 0.852). My recount agrees (godmorgon: 637 raw-only against 200 Sidon-only creak words). No human has
  labelled creak on Sidon audio, so which side is right for the lost words is open. Not a bug.

### 13.10 What I would do, in order

1. Free: save per-word scores; flag the leaked SR words; add the speaker bootstrap; re-read the r / n / v2 gate with
   those. (Sections 1, 4, 8.4.)
2. Free: show the user the per-speaker +1 / +2 shares of the present labels and ask what +2 should mean (two steps,
   or percentile steps). (Section 2.)
3. With the Round 10 retrain, if the user says yes: build augmented copies for all round dirs, drop the noisy step
   choice, exclude SR by recording and host voice, score dev rows on the word. One run changes several things, so run the plain Round 10 recipe
   beside it. (Sections 1, 3, 5.)
4. Only with a separate yes: relabel and fine-tune VX3 on the new creak steps. (Section 2.)

### 13.11 Short recordings, corrected in Knarr 1.6.0 (2026-12-22)

Knarr was trained and tested on 10 s clips. On shorter recordings every score rose: WavLM's features change when there is little speech around
the word. The scoring network itself sees only 7 frames on each side, and zero padding does not help.

**The change.** A signal under 10 s is extended cyclically to 10 s (its own end before it, its own beginning after it), encoded, and only the
signal's own frames are returned. Each repeat is a whole number of 20 ms hops, so the frame times and the number of frames stay as they were. The
padding between repeats is under 20 ms of zeros. The models are unchanged.

**Test.** The 517 words of the evaluation sample and the test set (160 creaky, 357 modal), unweighted, each in its 10 s clip and in cuts of that
clip. False alarms and recall are at 0.5. The limits were fixed before the test: for 2 s and 3 s cuts, false alarms within 0.03 and AUC within
0.01 of the 10 s clip.

| Recording | AUC 1.5.0 | AUC 1.6.0 | False alarms 1.5.0 | False alarms 1.6.0 | Recall 1.5.0 | Recall 1.6.0 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 s clip | 0.879 | 0.879 | 0.101 | 0.101 | 0.644 | 0.644 |
| 3 s, word in the middle | 0.869 | 0.876 | 0.193 | 0.095 | 0.762 | 0.656 |
| 2 s, word in the middle | 0.867 | 0.878 | 0.275 | 0.095 | 0.819 | 0.644 |
| 2 s, word at the start | 0.867 | 0.879 | 0.207 | 0.098 | 0.806 | 0.613 |
| 2 s, word at the end | 0.858 | 0.870 | 0.252 | 0.087 | 0.775 | 0.644 |

Both lengths pass. The 95 % intervals over 140 speakers for the change from the 10 s clip are −0.019 to +0.007 (2 s) and −0.023 to +0.010 (3 s)
for false alarms, and −0.010 to +0.008 and −0.010 to +0.005 for AUC. The higher recall of 1.5.0 on short cuts came from the raised scores, not
from better ranking. Single words still move: the mean absolute change from the 10 s clip is 0.04 in the middle of a 2 s cut and 0.06 at its
edges (0.16 and 0.16–0.17 in 1.5.0).

- **Not covered (added 2026-12-26):** a last piece under 10 s of a recording over 30 s, which still scores too high (section 14.1).
- **10 s or more:** the features are bit-identical to 1.5.0 (ten signals of 10 s and longer, some over the 30 s chunk length).
- **Just under 10 s:** in 9.9 s cuts the two versions differ by 0.004 on average (largest 0.08). Both differ from the 10 s clip by 0.032 on
  average, more than the 0.02 set in advance for this check, so that check fails for both versions; the cut itself moves scores that much.
- **Very short:** signals of 25 ms to 0.5 s give finite scores; under 25 ms the answer is `INSUFFICIENT_SUPPORT`, as before. These lengths were
  checked for errors only, not for accuracy.
- **Other models:** the change applies to all of them. On 120 of the words in 2 s cuts, without the voicing check, the mean change from the 10 s
  clip went from +0.12 to −0.03 for F4N2 and from +0.06 to −0.02 for Knarr v2.

**What it means for users.** Scores of recordings under 10 s made with 1.5.0 or earlier are too high and should be computed again. A threshold
chosen on such scores should be chosen again. If the same speaker's neighbouring speech is available, scoring the longer recording is better
than repeating a short one.

## 14. Reviews of 2026-12-22 and 2026-12-26

Two read-only reviews of Knarr r, its training data and its evaluation. Nothing was retrained and the package is unchanged (1.6.0). Intervals are
95 %, resampling speakers. "Macro" is the mean of the per-group AUCs, "pooled" one AUC over all words; Round 8 is the set of speaker-relative
labels (section 8).

### 14.1 Known problem: a short last piece of a long recording scores too high (open)

Recordings over 30 s are encoded in 30 s pieces that start every 28 s. The last piece is whatever is left, between 2 and 30 s. The fix of 1.6.0
(section 13.11) looks only at the length of the whole recording, so a short last piece is still encoded alone. This concerns recordings that are 2–10 s
longer than a multiple of 28 s: 30–38 s, 58–66 s, 86–94 s and so on. Only the words in the last piece are affected.

Measured on the stored scores of Knarr r for 75,849 recordings of 40 corpora (16.0 M words, noise-reduced audio). These are shares of words that
score 0.6 or more, not errors against human labels:

| Recordings | Last piece | Words in it | In the last piece | In the 10 s before | Ratio |
| --- | --- | --- | --- | --- | --- |
| short last piece | 2–5 s | 5,644 | 0.243 | 0.117 | 2.07 |
| short last piece | 5–8 s | 11,260 | 0.214 | 0.127 | 1.70 |
| short last piece | 8–10 s | 11,678 | 0.192 | 0.120 | 1.60 |
| control: full length, the same last seconds | 22–24 s | 0.5–1.6 M | 0.132–0.136 | 0.135–0.138 | 0.96–1.01 |
| control: recording ends early, long last piece | 12 s or more | 29–94 k | 0.154–0.174 | 0.132–0.141 | 1.16–1.23 |

The end of a speaker's material is somewhat creakier in itself (second control, about 1.2), so the short piece adds a factor of about 1.4–1.7. It
touched 28,582 words (0.18 %) in 2,022 recordings (2.7 %).

**Until it is fixed:** for such a recording, cut the audio yourself so that the last piece is at least 10 s, or score its last 30 s separately
and use those scores for the last words. The planned correction starts a short last piece earlier, 30 s before the end, rounded to a whole 20 ms hop. It
is not implemented.

### 14.2 How sure are the comparisons?

- **r against F4N2** (evaluation sample, 317 words): macro +0.056 [+0.023, +0.084], pooled +0.048 [−0.006, +0.097].
- **r against n is not established:** macro +0.007 [−0.006, +0.018], pooled +0.016 [0.000, +0.035]. Without the words whose recording also occurs in the
  training data (225 words left), r has 0.792 pooled and 0.851 macro, and r against n is +0.016 [−0.001, +0.041]. That overlap (section 13.1) does not
  change the ranking of the models.
- **What the sample can show.** For two similar models the smallest detectable gain is about 0.017 unweighted and 0.025 pooled. All
  recipes since Round 4 lie in one band, macro 0.839–0.849 and pooled 0.789–0.811. Rounds 3 and 4 together gave +0.018 macro.
- **Correction (2026-12-26): "three seeds".** The three networks of a Knarr version start from three *different* F4N2 checkpoints; they are not three
  repetitions of one training. Alone, r's three networks have pooled AUC 0.825, 0.761 and 0.792. The spread over starts is 0.012 macro and 0.027 pooled
  (SD). How much a repeated training with another batch order differs has never been measured, so no small difference in this report has been tested
  against it.

### 14.3 Where Knarr r is wrong

- **At 0.5 it misses more than it invents.** On the evaluation sample, precision / recall are 0.66 / 0.42 at 0.5, 0.60 / 0.53 at 0.3 and
  0.53 / 0.71 at 0.1.
- **Many misses are confident.** Of 56 errors at 0.5, 26 are words labelled creaky that score under 0.1. The share of words labelled creaky by score:
  3 % under 0.005 (118 words), 18 % at 0.005–0.02, 24 % at 0.02–0.1, 38–41 % at 0.1–0.6 and 81 % above 0.6. A high score is reliable; a score of 0.05 is
  not a clear no.
- **Low voices are harder, probably.** In clips with a typical F0 under 120 Hz the AUC is 0.744 [0.652, 0.845] (85 words, 50 speakers), with false
  alarms 0.136 and recall 0.46; at 120 Hz or more it is 0.894 (232 words). The difference excludes zero in the evaluation sample
  [−0.253, −0.025] but not with the test set added (0.811 against 0.903, [−0.183, +0.002]). One possible cause is that the pseudo-labels are skewed: 61 % of
  them are creaky under 120 Hz against 45 % above, while the human labels have 39 % and 40 %.
- **Even a 10 s clip is slightly short.** Repeating 10 s clips to 30 s lowers false alarms from 0.10 to 0.05 and recall from 0.67 to 0.64
  (250 words). The seams between the 30 s pieces do no harm (false alarms 0.06, recall 0.64, AUC 0.891).
- **Scores of v2 and r should not be mixed.** Over 22.1 M words of 36 corpora the share at 0.5 or more fell from 17.6 % (v2) to 15.6 % (r), and 4.4 % of
  the words changed side (714,023 down, 260,653 up). This is a change of model, not a measure of accuracy.

### 14.4 Trait and state

A word can be creaky because the speaker always creaks (trait) or because of something at that moment (state). The labels hold both. Within one
speaker, Knarr n orders the words as well as the annotator's own second rating does (0.841 against 0.796, 293 repeated words). Pooled
across speakers it is behind (0.746 against 0.833): it does not know each speaker's habit (section 8.4).

Simple ways to add the habit did not help r: the speaker's F0 and similar −0.003 [−0.011, +0.003], creak in the surrounding 3 s +0.002 [−0.009,
+0.012]. So the absolute score is the right one for "is this word creaky?" and for comparing words of one speaker. Compare speakers with care, and
use `--relative` for "more than usual for this speaker".

### 14.5 Tested on the existing features

- **Reading all 16 attention heads** instead of the present pooling: macro +0.027 [−0.004, +0.050] and unweighted +0.023 [+0.002, +0.049] on the
  evaluation sample, but 0.757 against 0.807 on Round 8, −0.050 [−0.072, −0.028], and worse for 10 of 11 speakers. Not adopted.
- **Averaging 12 or 33 networks:** no gain.
- **The marked creaky stretches** are already learnt: AUC 0.862 for frames inside words (19 development words).
- **A mean-teacher training** gave −0.012 on the Swedish test set. Not adopted.

### 14.6 What more labels could give

Besides F4N2's own labelled words, Knarr r is trained on 745 words labelled by ear (299 creaky) from 403 people. The labels themselves set a limit: hidden repeats got the
same label in 16 of 22 cases, 0.73 [0.52, 0.87].

- **Finishing Round 10** (section 12) is estimated to give +0.01 to +0.02 macro, at or under what the evaluation can show. Its kinds of words do
  contradict Knarr often (0.40–0.56 of them, against 0.12 for other random words), but 59 % of the errors lie outside those kinds.
- **New speakers** should matter more than more words from the same ones.
- **A blind second labelling** of 52 creak-labelled words (the 26 that Knarr scores under 0.1, mixed with 26 that it scores 0.6 or more) would show how
  many of the confident misses are label noise. It is proposed, not done.
- **Swedish EGG recordings** would give a signal that does not depend on one person's ear.

These are estimates and proposals, not results.

### 14.7 Known limitations

- One annotator, whose repeated labels agree in about three of four cases.
- The last words of recordings 2–10 s longer than a multiple of 28 s score too high (14.1).
- No calibrated threshold; at 0.5 creak is under-counted (14.3).
- Probably less accurate for low voices.
- No human creak labels from children, from old recordings or from several of the podcasts it has been used on. Its accuracy there is not known.
- Differences under about 0.02 AUC between versions cannot be told from chance with the present test data.

## 15. Reproduction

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


Sections 12–13, kept with the same non-public analysis code: the error profile `imp/prof_scores.py`, `imp/prof_acoustic.py`, `imp/prof_analyse.py`; the ablations s, t and u in `knarr_train.py` (phonation-preserving copies `imp/knarr_pp.py` via `imp/run_pp.sh`; training `imp/run_st.sh`, `imp/run_u.sh`; gates `imp/run_gate_st.sh`, `imp/run_gate_u.sh`); the Jev views `jevtiny_creak.py`, `toddler_creak.py` and `jev35_creak.py` with the MoE dispatch `mps_moe.py` (Jev 35B at Hugging Face revision `be16029396113b809b8ca5212b7851152f67fda4`; about 70 GB of unified memory); the mining pool `pool_build.py`, `pool_clips.py`, `mine_score.py`, `mine_acoustic.py`; Round 10 `r10_select.py`, `ctx_words.py`, `build_page.py`, `r10_items.py`, `mock_test.py`. The reviewers' check scripts of section 13 are in the lab's private tools repository.

Section 14: the reviewers' check scripts are kept with the same non-public analysis code.
