# Profora

> A full-stack pronunciation practice application that combines generative AI, text-to-speech, browser-based voice recording, and audio analysis to provide users with pronunciation accuracy feedback.

<p align="center">
  <img src="docs/profora-interface.png" alt="Profora pronunciation interface" width="750">
</p>

## Overview

Profora is a full-stack voice pronunciation application designed to make speaking practice more interactive and measurable.

Users are given a phrase to pronounce along with a reference recording. They can then record their own pronunciation directly in the browser. The recorded audio is sent to a Flask backend, where it is processed and scored phoneme by phoneme with a **wav2vec2 phoneme recognizer** and a **Goodness of Pronunciation (GOP)** algorithm, so users see exactly which sounds they got wrong and what they said instead.

Both the reference audio and the user-recorded audio can be viewed and scrubbed through.

The project combines a **React + TypeScript frontend** with a **Python + Flask backend**, while using **Qwen 2.5**, **Hugging Face**, and **Edge TTS** to generate and provide reference pronunciation material.

---

## Features

- **Browser-based voice recording**
  - Record pronunciation directly through the web application.

- **Reference pronunciation**
  - Listen to an example pronunciation before practicing.

- **Real-time waveform visualization**
  - Visualize both the reference and recorded audio.

- **AI-generated practice phrases**
  - Generate pronunciation practice material using Qwen 2.5 through Hugging Face.

- **Text-to-speech reference audio**
  - Converts generated phrases into spoken reference audio using Edge TTS.

- **Phoneme-level pronunciation scoring**
  - Scores every expected sound, flags substitutions (e.g. /θ/ → /s/) and omitted sounds, and colors each word by accuracy.

- **Repeatable practice workflow**
  - Generate new phrases and continue practicing.

---

## Architecture

Profora uses a React frontend and Flask backend connected through an audio-processing pipeline.

<p align="center">
  <img src="docs/profora-pipeline.png" alt="Profora system architecture" width="900">
</p>

## How Scoring Works

The scorer lives in [`flask-server/pronunciation.py`](flask-server/pronunciation.py).

1. **Expected phonemes:** the target sentence is converted to ARPAbet phonemes with `g2p_en`, then mapped onto the phoneme vocabulary of [`facebook/wav2vec2-lv-60-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft), a wav2vec 2.0 model fine-tuned for phoneme recognition.
2. **Acoustic model:** the recording is run through wav2vec2 to get frame-level phoneme log-probabilities (one frame every 20 ms).
3. **Goodness of Pronunciation:** for each expected phoneme, the CTC likelihood of the sentence is compared against every alternative sentence in which that phoneme is substituted by another English phoneme or deleted:

   `GOP = log P(audio | expected) − max over alternatives log P(audio | alternative)`

   A positive GOP means the expected sound fits the audio best. A negative GOP means another sound fits better, and that sound is reported as what was heard. The GOP is mapped to a 0–100 score with a sigmoid. All hypotheses are scored in one batched `ctc_loss` call (about 0.2 s for a 7-word sentence).
4. **Accepted variants:** normal General American variants, such as a flapped T in "butter" or a reduced vowel, count as correct.
5. **Word timing:** Viterbi forced alignment gives start and end times for each word.

The old score compared Resemblyzer speaker embeddings, which measure *who* is speaking rather than *what* was said, so it mostly rewarded sounding like the TTS voice. The phoneme-based score is speaker-independent and no longer needs the reference audio.

Run the scoring tests (synthetic data, no model download) from `flask-server/`:

```
python -m pytest test_pronunciation.py
```

## Tech Stack

### Frontend

- **React 19**
- **TypeScript**
- **Vite**
- **Axios**
- **React Voice Visualizer**
- **Browser MediaRecorder / audio APIs**

### Backend

- **Python**
- **Flask**

### AI & Speech

- **Qwen 2.5**
- **Hugging Face**
- **Microsoft Edge TTS**
- **wav2vec 2.0** (phoneme recognition)
- **PyTorch** (CTC scoring)
- **g2p_en** (grapheme-to-phoneme)

### Development

- **Git / GitHub**
- **REST API communication**
- **Audio processing**


## Future Improvements
 - Calibrate scores against expert ratings on the speechocean762 dataset
 - Prosody feedback (stress and intonation)
 - User accounts and practice history
 - Deploying app for public use
