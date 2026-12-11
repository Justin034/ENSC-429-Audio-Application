# ENSC 429 – Audio Processing Application

A Python desktop application for applying digital signal processing (DSP) effects to audio. Load or record an audio clip, build a queue of effects (pitch shift, autotune, speed change, equalizer, echo), and run them in order to produce an edited WAV file.

Several effects are implemented from first principles (a manual STFT, phase vocoder, resampling, and grain-based pitch shifting) rather than relying only on library calls.

---

## Features

| Effect | What it does | User parameters |
|---|---|---|
| **Pitch** | Shifts the pitch up or down without changing duration | Semitones, −24 to +24 |
| **Autotune** | Detects the key of the audio and snaps sung notes to the nearest note in that scale | None (automatic) |
| **Speed** | Speeds up or slows down playback without changing pitch | Speed factor, 0.1× to 5.0× |
| **Equalize** | Boosts or cuts three frequency bands | Low / Mid / High gain, −10 to +10 dB |
| **Echo** | Adds three decaying echoes after the original sound | None (fixed) |
| **Record** | Records audio from the default microphone | None (10 s max, 44.1 kHz, mono) |

---

## Installation

Requires Python 3 and the following packages:

```bash
pip install PyQt6 librosa numpy scipy sounddevice soundfile matplotlib ipython
```

> `sounddevice` also requires the PortAudio system library (on Ubuntu: `sudo apt install libportaudio2`).
> `matplotlib` and `ipython` are currently imported by `echo.py` and `equalize.py` but are not used at runtime.

---

## Usage

Run the application from the project directory:

```bash
python UI_Audio.py
```

1. **Load audio** – click **Select Audio File** and choose a `.wav`, `.mp3`, `.flac` or `.ogg` file.
   Or click **Record Audio** to record up to 10 seconds (saved as `recorded_audio.wav`; press Enter in the terminal to stop early), then load that file with **Select Audio File**.
2. **Queue effects** – click any effect button. Effects with parameters open a dialog. Effects can be added multiple times and in any order.
3. **Review** – click **Show Current Task Queue** to list the queued effects.
4. **Run** – click **Run All Tasks**. Effects are applied in the order they were added.
5. **Output** – the result is saved as `Edited_File.wav` in the current working directory (overwritten on each run).

---

## How Each Effect Works

### Pitch (`pitch.py`)
Pitch shifting is done in two steps:
1. **Time-stretch** with a manually implemented **phase vocoder**: the signal is converted to a spectrogram (STFT, 2048-sample Hann frames, 512-sample hop), frames are re-spaced by the pitch ratio, and phases are accumulated so the result stays coherent.
2. **Resample** back to the original length with linear interpolation, which raises or lowers every frequency by the ratio `2^(semitones/12)`.

### Speed (`speed.py`)
Uses the same manual phase vocoder as Pitch, but **without** the resampling step, so duration changes while pitch is preserved.

### Equalize (`equalize.py`)
Converts the audio to the frequency domain with an STFT, multiplies the magnitude of each band by its gain (converted from dB with `10^(dB/20)`), and converts back with an inverse STFT. The original phase is kept.

| Band | Frequency range | Typical content |
|---|---|---|
| Low | < 400 Hz | Bass, kick drum |
| Mid | 400 Hz – 3 kHz | Vocals, guitar, piano |
| High | > 3 kHz | Treble, cymbals, clarity |

### Echo (`echo.py`)
Builds an **impulse response** containing the original signal plus three delayed, attenuated copies, and **convolves** it with the audio:

| Echo | Delay | Amplitude |
|---|---|---|
| 1 | 0.5 s | 0.5 |
| 2 | 0.6 s | 0.3 |
| 3 | 0.7 s | 0.1 |

The output is longer than the input by 0.7 s (the echo tail) and is normalized to prevent clipping.

### Autotune (`autotune.py`)
1. **Lowpass filter** – 5th-order Butterworth at 18 kHz to remove high-frequency noise (skipped when the sample rate is below 36 kHz).
2. **Pitch tracking** – `librosa.pyin` estimates the fundamental frequency every 512 samples (≈ 11.6 ms) between C2 and C7, and marks unvoiced frames.
3. **Key detection** – the audio is split into 2.5 s segments. For each segment, a chromagram (energy per pitch class C, C#, …, B) is compared against major and minor scale templates in all 12 keys; the best match is that segment's key.
4. **Note correction** – each detected pitch is converted to a MIDI note number, rounded, and snapped to the nearest note in the segment's scale.
5. **Resynthesis** – grain-based pitch shifting: for each frame, a 2048-sample grain is read at spacing `r = f_corrected / f_original` (scaling its frequencies by `r`), Hann-windowed, and overlap-added back at its original position. The sum is divided by the total window weight to keep the volume constant.

Corrections are applied instantly (a "hard snap"), which gives the characteristic robotic autotune sound.

---

## Project Structure

```
UI_Audio.py   PyQt6 interface: file loading, task queue, runs effects, writes output
pitch.py      Manual STFT / ISTFT, phase vocoder, resampling, pitch shift
speed.py      Manual STFT / ISTFT and phase vocoder for time-stretching
equalize.py   3-band STFT equalizer
echo.py       Convolution-based multi-echo
autotune.py   Pitch tracking, key detection, scale snapping, grain-based resynthesis
record.py     Microphone recording with sounddevice
```

Every effect follows the same interface: it takes `(y, sr)` (audio samples and sample rate) and returns `(y, sr)`, which lets effects be chained in any order.

---

## Known Limitations

- **Equalize as the last effect** – Equalize returns floating-point audio while the other effects return 16-bit integers. If Equalize runs after another effect and is last in the queue, the output file will clip. Place Equalize earlier in the queue.
- **UI freezes during processing** – effects (especially Autotune's pitch tracking) run on the UI thread, so the window is unresponsive until they finish.
- **Recording**
  - Recording more than once per session does not work correctly; restart the app between recordings.
  - The window freezes while recording.
  - Early stop only works when the app was started from a terminal.
  - Recorded audio is not loaded automatically.
- **Silent or very short audio** (under ~2048 samples) can cause errors in Pitch and Speed.
- **Fixed output name** – every run overwrites `Edited_File.wav`.
- **Echo and Autotune have no adjustable settings** in the UI.
- **Autotune** may sound slightly grainy, and key detection can change between 2.5 s segments.
