> **Supporting document - HISTORICAL, FILTERED PUBLIC VERSION.** The 12 selected clip/source identifiers in the table of section 1 were replaced by `[ID omitted]`; everything else is verbatim. Section 5 ("pending") and section 6 are outdated.
> Copied from the private research workspace (`Recordings/_integration/`) on 2026-11-28. Not a Stage 1 submission file.
> Written on 2026-11-15/16, **before** the P0 split was frozen and before M0 was run; wherever this text says a split or baseline is "pending", the current state is in [`../../split-protocol/CURRENT_SPLIT_STATUS.md`](../../split-protocol/CURRENT_SPLIT_STATUS.md) and [`../../results/m0/README.md`](../../results/m0/README.md).

# Unified Voice Deepfake Detection — Listening Review v1

**Study:** Fake or Real: Voice Deepfake Detection  
**Stage:** Unified EDA — qualitative listening and spectrogram comparison  
**Date:** 2026-11-15  
**Dataset size:** 3,310 prepared four-second WAV files from five datasets  
**Listening selection:** 12 excerpts selected using a documented heuristic, not a random or statistically representative sample

## 1. Provenance and procedure

The following samples were selected using `eda_voice_listen_spectrogram_v1.py` and played sequentially through its `--play` mode. Corresponding spectrograms were exported with `--write` to `Recordings/_integration/eda/listening_spectrograms_v1/`. All excerpts are four seconds, 16 kHz, mono, PCM16. The assessment below records the human listener's qualitative observations; it does not constitute an objective measurement of synthesis quality or a blind listening experiment.

| Dataset | Selected audio | Relationship |
|---|---|---|
| ASVspoof5 | one Real clip and one Fake (A14) clip [IDs omitted] | Unpaired sources |
| CodecFake | one Real/Fake pair (speech_tokenizer) [IDs omitted] | Same source group [ID omitted] |
| M-AILABS | one Real clip [ID omitted] | Real-only reference |
| MLAAD-tiny | one Real/Fake pair (kokoro) [IDs omitted] | Same source group [ID omitted] |
| PhonemeDF | one Real clip and its four fakes: ChatterboxVC, MeloTTS, StarGANVC, XTTSv2 [IDs omitted] | Same source ID [omitted]; not necessarily temporally aligned |

## 2. Human listening observations

| Dataset | Listener observation | Interpretation to examine (hypothesis, not established finding) |
|---|---|---|
| ASVspoof5 | Clear audible distortions or artifacts were perceived | Some spoof artifacts may be perceptually salient in this example; different source recordings prevent attributing every difference to spoofing |
| CodecFake | Differences were perceived in pronunciation, timing/rhythm, or intonation | Audible distinctions may extend beyond simple amplitude statistics |
| MLAAD-tiny | Differences were perceived in pronunciation, timing/rhythm, or intonation | Prosodic or articulation differences warrant closer examination |
| PhonemeDF | Multiple types of audible differences were perceived across the example group | Different synthesis/conversion systems may introduce heterogeneous artifacts; individual systems were not separately rated |
| M-AILABS | No explicit listener judgment recorded | The sample was an authentic-only reference, not a Real/Fake comparison |

The observations are category-level notes. The listener did **not** separately identify exact artifacts, rate confidence or assign a score to each individual PhonemeDF generator.

## 3. Relation to uniform acoustic EDA

- **CodecFake:** Real/Fake median RMS values were approximately 0.0562/0.0551 and median energy activity 56.0%/55.8%, yet audible pronunciation/rhythm/intonation differences were reported in the selected pair. This motivates studying temporal and learned speech representations; it does not prove that an ML model relies on those cues.
- **ASVspoof5:** Median RMS values were 0.1070/0.1171 (Real/Fake), and near-full-scale indicators appeared in both classes. Visible or audible differences need to be interpreted cautiously because the selected Real and Fake are not paired.
- **MLAAD-tiny:** Median RMS 0.0470/0.0670 (Real/Fake) shows a dataset-level amplitude difference; the observed prosodic differences are a separate, qualitative cue.
- **PhonemeDF:** Median RMS 0.0508/0.0906 (Real/Fake), but the four Fake systems need individual analysis. The displayed group uses independent center crops, not proven phoneme alignment.

## 4. Limits and controls

1. The 12-item selection is illustrative, not statistically representative. No general prevalence of artifacts can be inferred.
2. The listener was shown dataset/class names, so the observations are **not blind** and may reflect expectation bias.
3. Same source identity does not establish sample-accurate alignment, especially for PhonemeDF.
4. ASVspoof5 is an unpaired comparison; M-AILABS has no Fake counterpart.
5. Listening alone cannot identify a specific synthesis mechanism, prove clipping, or establish a causal feature used by a classifier.
6. Before training, source-group-disjoint splitting and tests against dataset-origin shortcuts are still necessary.

## 5. Spectrogram review checklist (pending inspection)

Open and examine the exported figures, keeping the identical STFT parameters, 0–8 kHz frequency range and consistent dB display scale in mind.

- **ASVspoof5:** inspect broadband bursts, discontinuities, harmonics and low-energy segments; do not attribute unpaired differences to spoofing.
- **CodecFake:** examine harmonic structure, temporal transitions and onset/offset patterns within the same-source pair.
- **M-AILABS:** use the authentic example as a visual reference only.
- **MLAAD-tiny:** inspect differences in harmonic concentration, pauses and frequency-dependent energy; note potential nonalignment.
- **PhonemeDF:** compare Real with the four synthesis/conversion systems, focusing on system-specific patterns rather than point-by-point time alignment.

**Pending:** visually inspect the actual PNG files before reporting any specific spectrogram observations or asserting that an audible artifact is visible.

## 6. Follow-up

Once visual evidence has been reviewed, append observations per figure and link each claim to the exact filename and relevant time/frequency region. Then synthesize the findings in a confounding-factors section, including the Real-only composition of M-AILABS, 80% Fake in PhonemeDF, incomplete MLAAD speaker metadata, class-dependent RMS and activity differences, and varying crop policies.

## Output provenance

- Master Manifest SHA-256: `314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb`
- Listening selection CSV SHA-256: `e27126f07a5ed9777a9ab1bed5b32face1ee4f6064000a23ea6f12ab09113a28`
- Acoustic EDA per-file CSV SHA-256: `4f49f5e2345328c2c807c1152f54ba8806ca47183da9c5ee50c10e98f294647e`
