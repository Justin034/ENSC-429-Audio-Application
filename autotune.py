import librosa
import numpy as np
import scipy.signal
import pitch

def scale_autotune(y, sr):

    # Major and Minor Scales used for determing the notes in the scale (0 = root, etc)
    def major_scale(root):
        return sorted([(root + i) % 12 for i in [0, 2, 4, 5, 7, 9, 11]])

    def minor_scale(root):
        return sorted([(root + i) % 12 for i in [0, 2, 3, 5, 7, 8, 10]])
    
    # Butterworth Lowpass
    # Passing fs=sr lets scipy normalize the cutoff against Nyquist (sr / 2) itself.
    # output='sos' returns second-order sections, which stay numerically stable at higher orders
    # (a 5th-order (b, a) filter can lose precision when the cutoff is close to Nyquist).
    def butter_lowpass(cutoff_hz, sr, order):
        return scipy.signal.butter(order, cutoff_hz, btype='low', fs=sr, output='sos')

    # Key detection
    def detect_key(y_segment, sr):

        if len(y_segment) < 1024 or np.max(np.abs(y_segment)) < 1e-5:
            return 'major', 0
        
        # Determines the amount of energy of each pitch in 12 bins to denote C, C#, etc. and determines mean
        chroma = librosa.feature.chroma_stft(y=y_segment, sr=sr, n_fft=1024, tuning=0)
        mean_chroma = np.mean(chroma, axis=1)

        # Template major and minor
        template_M = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1])
        template_m = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0])
        scores = []

        # Computes the dot product of the templates and the mean_chroma vector
        # Higher the value = more likely the scale to be -> Correlation of energy to appropriate scale
        for i in range(12):
            score_M = np.dot(np.roll(template_M, i), mean_chroma)
            score_m = np.dot(np.roll(template_m, i), mean_chroma)
            scores.append(('major', i, score_M))
            scores.append(('minor', i, score_m))

        # Finds the highest relevant score and declares that to be the segments scale (Returns the major or minor and its base note)
        key_type, key_root, _ = max(scores, key=lambda x: x[2])
        return key_type, key_root


    #------------------ MAIN CODE ----------------------#

    # Setup parameters for segment duration and necessary frame size / hop length
    audio_length = 2.5
    hop_length = 512
    frame_length = 2048

    # librosa requires floating-point audio (input may be int16 from a previous effect)
    y = np.asarray(y, dtype=np.float64)

    # Low pass to get rid of high pitch noise
    # The cutoff must be below Nyquist (sr / 2); at low sample rates (e.g. 16 kHz or 32 kHz)
    # there is no content above 18 kHz to remove, so the filter is skipped.
    cutoff_hz = 18000
    if cutoff_hz < sr / 2:
        sos = butter_lowpass(cutoff_hz=cutoff_hz, sr=sr, order=5)
        y = scipy.signal.sosfilt(sos, y)

    # Double checking minimum size requiremnts / not enough energy
    if np.max(np.abs(y)) < 1e-5 or len(y) < 2048:
        f_0 = np.full(len(y) // hop_length, np.nan)
    else:
        # Storing fundamental pitches of each frame
        f_0, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr,
            hop_length=hop_length
        )

    #-------Storage of correct pitches---------*
    f0_corrected = np.copy(f_0)

    # Calculating the number of frames per segment and the num of total segments
    frames_per_seg = int(audio_length * sr / hop_length)
    num_seg = int(np.ceil(len(f_0) / frames_per_seg))

    for i in range(num_seg):
        start = i * frames_per_seg
        end = min((i + 1) * frames_per_seg, len(f_0))
        y_seg = y[int(start * hop_length):int(end * hop_length)]

        # Sizing check of segment
        if len(y_seg) < 1024 or np.max(np.abs(y_seg)) < 1e-5:
            continue 

        # Detecting key of the segment
        key, root = detect_key(y_seg, sr)
        scale = major_scale(root) if key == 'major' else minor_scale(root)

        # Scaling through each frame of the segment
        for j in range(start, end):
            if not np.isnan(f_0[j]):

                # Converts the fundamental frequency to the MIDI scale and rounds to best fit MIDI
                midi_converted = librosa.hz_to_midi(f_0[j])
                rounded = int(np.round(midi_converted))
                base_note = rounded % 12

                # Calculating distance of fundamental note to the allowed notes per the scale and finds shortest distance
                # Base = 1 and scale [0, 3, 5...], it'll assume 0 to be the closest
                delta = [(abs((base_note - n + 12) % 12), n) for n in scale]
                _, closest = min(delta)
                shift = (closest - base_note + 12) % 12

                # Distance will dictate if it is a round down or a round up and store accordingly
                corrected_midi = rounded + shift if shift < 6 else rounded - (12 - shift)
                f0_corrected[j] = librosa.midi_to_hz(corrected_midi)

    #--------Pitch Shift and Output section----------#
    # Grain-based pitch shift: each grain is read at spacing r (scaling its frequencies by r),
    # Hann-windowed, and overlap-added back at its original position.
    N = frame_length
    window = np.hanning(N)
    offsets = np.arange(N) - N // 2
    sample_idx = np.arange(len(y))
    y_autotuned = np.zeros(len(y))
    norm = np.zeros(len(y))

    for i, (f_orig, f_corr) in enumerate(zip(f_0, f0_corrected)):
        if np.isnan(f_orig) or np.isnan(f_corr) or f_orig <= 0:
            r = 1.0
        else:
            r = f_corr / f_orig

        # Grain centred on the frame, matching pyin's center=True
        c = i * hop_length
        grain = np.interp(c + offsets * r, sample_idx, y, left=0.0, right=0.0) * window

        start = c - N // 2
        lo, hi = max(start, 0), min(start + N, len(y))
        if lo >= hi:
            continue
        y_autotuned[lo:hi] += grain[lo - start:hi - start]
        norm[lo:hi] += window[lo - start:hi - start]

    # Undo the window overlap gain
    y_autotuned /= np.maximum(norm, 1e-8)

    peak = np.max(np.abs(y_autotuned)) if len(y_autotuned) else 0
    if peak > 0:
        y_autotuned /= peak
    return np.int16(y_autotuned * 32767), sr