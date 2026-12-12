import os
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(os.getcwd(), ".cache"))

import torchaudio
import torch
#from audioseal import AudioSeal
from scipy.signal import firwin, butter, filtfilt, sosfiltfilt
import numpy as np
from sklearn.metrics import roc_curve, auc, f1_score, recall_score, precision_score
from encodec import EncodecModel
from TTS.api import TTS
from demucs.pretrained import get_model
from demucs.apply import apply_model
from hop_skip_jump import HopSkipJump

def yourtts_vc_transform(audio, sr):
    # Save input audio to a temp file
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.wav")
        torchaudio.save(input_path, audio, sr)

        # Load YourTTS model
        tts = TTS(model_name="voice_conversion_models/multilingual/vctk/freevc24", progress_bar=False).to("cuda")
        # Perform voice conversion
        # NOTE: YourTTS expects file paths for source and reference
        output_path = os.path.join(tmpdir, "output.wav")
        tts.voice_conversion_to_file(
            source_wav=input_path,
            target_wav=input_path,
            file_path=output_path,
        )
        # Load the converted audio
        converted, _ = torchaudio.load(output_path)
    return converted

def load_audio_folder(folder, sr=16000):
    audio_list = {}
    cnt = 0
    for fname in os.listdir(folder):
        
        if fname.endswith('.wav'):
            cnt += 1
            name = fname[:-4]
            audio, file_sr = torchaudio.load(os.path.join(folder, fname))
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            if file_sr != sr:
                resampler = torchaudio.transforms.Resample(orig_freq=file_sr, new_freq=sr)
                audio = resampler(audio)
            audio_list[name] = audio

        if cnt >= 1000:
            break
    
    return audio_list

def demucs_separation(audio, sr):
    model = get_model('htdemucs')
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    with torch.no_grad():
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)  # [1, samples]
        if audio.shape[0] == 1:
            audio = audio.repeat(2, 1)  # [2, samples] — stereo
        if audio.dim() == 2:
            audio = audio.unsqueeze(0)  # [1, 2, samples]
        audio = audio.to(device)

        sources = apply_model(model, audio, device=device)
        if isinstance(sources, dict):
            vocals = sources['vocals']
        else:
            # sources: [batch, source, channels, samples]
            vocals = sources[0, 3]
        vocals = vocals.squeeze()  # Remove all singleton dimensions
        if vocals.ndim > 1:
            vocals = vocals[0].reshape(-1)  # Take the first channel if still multi-dimensional
        vocals = vocals.cpu()
    return vocals


        
# Define filters
def applyFilter(data, lowcut, highcut, sr, order=5):
    if lowcut is None and highcut:
        # Low-pass mode
        sos = butter(order, highcut, btype='low', fs=sr, output='sos')
    elif highcut is None and lowcut:
        # High-pass mode
        sos = butter(order, lowcut, btype='high', fs=sr, output='sos')
    else:
        # Band-pass mode
        sos = butter(order, [lowcut, highcut], btype='band', fs=sr, output='sos')
    # sos = butter(order, [lowcut, highcut], btype='band', fs=sr, output='sos')
    return sosfiltfilt(sos, data)
    # taps = firwin(numtaps, [lowcut, highcut], pass_zero=False, fs=sr)
    # return filtfilt(taps, [1.0], data)

def time_stretch(waveform, rate):
    n_fft = 1024
    hop_length = 256
    window = torch.hann_window(n_fft, device=waveform.device)

    spec = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    stretched_spec = torchaudio.transforms.TimeStretch(n_freq=n_fft // 2 + 1, fixed_rate=rate)(spec)
    stretched_waveform = torch.istft(stretched_spec, n_fft=n_fft, hop_length=hop_length, window=window)
    return stretched_waveform

def apply_transformations(audio, sr):
    transforms = {}

    # Re-encoding (simulate by saving/loading as WAV)
    # torchaudio.save("temp.wav", audio.squeeze(0), sample_rate=sr)
    # reencoded, _ = torchaudio.load("temp.wav")
    # transforms['reencoded'] = reencoded.unsqueeze(0)

    # None
    transforms['None'] = audio
    
    # Noise addition
    noise = torch.randn_like(audio) * 0.01
    transforms['Noise'] = audio + noise

    # Low-pass filtering
    lp = applyFilter(audio.squeeze().cpu().numpy(), None, 3000, sr).copy()
    transforms['Lowpass'] = torch.tensor(lp, dtype=audio.dtype).unsqueeze(0)

    # High-pass filtering
    hp = applyFilter(audio.squeeze().cpu().numpy(), 5000, None, sr).copy()
    transforms['Highpass'] = torch.tensor(hp, dtype=audio.dtype).unsqueeze(0)

    # Band-pass filtering
    bp = applyFilter(audio.squeeze().cpu().numpy(), 3000, 5000, sr).copy()
    transforms['Bandpass'] = torch.tensor(bp, dtype=audio.dtype).unsqueeze(0)

    # Time-stretching
    speed_rate = [0.8, 1.2]
    for rate in speed_rate:
        stretched = time_stretch(audio, rate)
        transforms[f'Speed({rate}x)'] = stretched
        

    # Pitch-shifting
    pitch = torchaudio.transforms.PitchShift(sr, n_steps=2)(audio)
    transforms['Pitch'] = pitch

    # Boost (simple gain)
    transforms['Boost'] = audio * 2.0

    # Duck (attenuate)
    transforms['Duck'] = audio * 0.5

    # Echo (simple delay)
    delay = 500
    echo = torch.zeros_like(audio)
    echo[..., delay:] = audio[..., :-delay] * 0.6
    transforms['Echo'] = audio + echo

    # Randomized local masking
    mask = audio.clone()
    idx = torch.randint(0, mask.shape[-1], (int(mask.shape[-1] * 0.1),))
    mask[..., idx] = 0
    transforms['Mask'] = mask

    # Pink noise
    pink = torch.randn_like(audio) * 0.01
    transforms['Pink'] = audio + pink

    # White noise
    white = torch.randn_like(audio) * 0.02
    transforms['White'] = audio + white


    # Smooth (lowpass again, stronger)
    smooth = applyFilter(audio.squeeze().cpu().numpy(), 20, 1500, sr).copy()
    transforms['Smooth'] = torch.tensor(smooth, dtype=audio.dtype).unsqueeze(0)


    # Resampling
    resampled = torchaudio.transforms.Resample(sr, sr // 2)(audio)
    transforms['Resampled'] = resampled

    # Downsampling
    down = audio[..., ::2]
    transforms['Downsampled'] = down

    # Cropping
    crop = audio[..., :audio.shape[-1] // 2]
    transforms['Cropped'] = crop

    # Concatenation (repeat audio)
    concat = torch.cat([audio, audio], dim=-1)
    transforms['Concat'] = concat

    # EnCodec transformation
    # try:
    encodec_model = EncodecModel.encodec_model_24khz()
    encodec_model.set_target_bandwidth(6.0)

    wav = audio.cpu().numpy()
    if wav.ndim == 2:
        wav = wav[0]
    wav = torch.tensor(wav)
    if wav.dim() == 1:
        wav = wav.unsqueeze(0).unsqueeze(0)  # [1, 1, samples]
    elif wav.dim() == 2:
        wav = wav.unsqueeze(0)
    if sr != 24000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=24000)
        wav = resampler(wav)
            
    with torch.no_grad():
        encoded_frames = encodec_model.encode(wav)
        decoded = encodec_model.decode(encoded_frames)
    transforms['Encodec_nosmooth'] = decoded
    
    decoded_wav = decoded
    if sr != 24000:
        resampler = torchaudio.transforms.Resample(orig_freq=24000, new_freq=sr)
        decoded_wav = resampler(decoded_wav)
    transforms['EnCodec'] = decoded_wav
    # except Exception as e:
    #     print(f"EnCodec transformation failed: {e}")

    # YourTTS voice conversion
    try:
        yourtts_vc = yourtts_vc_transform(audio, sr)
        transforms['YourTTS'] = yourtts_vc
    except Exception as e:
        print(f"YourTTS VC failed: {e}")

    # Demucs source separation (vocals)
    # try:
    vocals = demucs_separation(audio, sr)
    transforms['Demucs-Vocals'] = vocals
    #except Exception as e:
    #   print(f"Demucs separation failed: {e}")


    # HopSkipJump attack (adversarial perturbation)
    try:
        hsj = HopSkipJump()
        audio_np = audio.squeeze().cpu().numpy()
        adv_audio_np = hsj.generate(audio_np, sr)
        adv_audio = torch.tensor(adv_audio_np, dtype=audio.dtype).unsqueeze(0)
        transforms['HopSkipJump'] = adv_audio
    except Exception as e:
        print(f"HopSkipJump attack failed: {e}")
    

    return transforms

def apply_noise(audio, sr):
    transforms = {}

    # Re-encoding (simulate by saving/loading as WAV)
    # torchaudio.save("temp.wav", audio.squeeze(0), sample_rate=sr)
    # reencoded, _ = torchaudio.load("temp.wav")
    # transforms['reencoded'] = reencoded.unsqueeze(0)

    # None
    transforms['None'] = audio
    
    # Noise addition
    noise = torch.randn_like(audio) * 0.1
    transforms['Noise 0.1'] = audio + noise

    noise = torch.randn_like(audio) * 0.2
    transforms['Noise 0.2'] = audio + noise

    noise = torch.randn_like(audio) * 0.3
    transforms['Noise 0.3'] = audio + noise

    noise = torch.randn_like(audio) * 0.4
    transforms['Noise 0.4'] = audio + noise

    noise = torch.randn_like(audio) * 0.5
    transforms['Noise 0.5'] = audio + noise

    noise = torch.randn_like(audio) * 0.6
    transforms['Noise 0.6'] = audio + noise

    noise = torch.randn_like(audio) * 0.7
    transforms['Noise 0.7'] = audio + noise

    noise = torch.randn_like(audio) * 0.8
    transforms['Noise 0.8'] = audio + noise

    noise = torch.randn_like(audio) * 0.9
    transforms['Noise 0.9'] = audio + noise

    noise = torch.randn_like(audio) * 1.0
    transforms['Noise 1.0'] = audio + noise
    

    return transforms

def evaluate(scores_pos, scores_neg, best_thresholds=None):
    results = {}
    for name in scores_pos.keys():
        y_true = np.array([1]*len(scores_pos[name]) + [0]*len(scores_neg[name]))
        y_scores = np.array(scores_pos[name] + scores_neg[name])
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        n_pos = len(scores_pos[name])
        n_neg = len(scores_neg[name])
        n_total = n_pos + n_neg
        accs = (tpr * n_pos + (1 - fpr) * n_neg) / n_total
        best_idx = np.argmax(accs)
        threshold_index = best_idx if best_thresholds is None else np.argmin(np.abs(thresholds - best_thresholds))
        auc_score = auc(fpr, tpr)
        y_pred = (y_scores >= thresholds[threshold_index]).astype(int)
        results[name] = {
            "Best Accuracy": accs[threshold_index],
            "TPR": tpr[threshold_index],
            "FPR": fpr[threshold_index],
            "AUC": auc_score,
            "Threshold": thresholds[threshold_index],
            "Precision": precision_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred)
        }
    return results

def normalize_audio_shape(x: torch.Tensor) -> torch.Tensor:
    """
    Ensure audio tensor is 2D: (channels, num_samples)
    """
    if x.ndim == 1:
        # (N,) -> (1, N)
        x = x.unsqueeze(0)

    elif x.ndim == 2:
        # Could be (N, C) or (C, N)
        if x.shape[0] > x.shape[1]:
            # Heuristic: assume (N, C) -> transpose
            x = x.T

    elif x.ndim == 3:
        # Common cases: (B, C, N) or (C, N, 1)
        if x.shape[0] == 1:
            x = x.squeeze(0)      # (1, C, N) -> (C, N)
        elif x.shape[-1] == 1:
            x = x.squeeze(-1)     # (C, N, 1) -> (C, N)
        else:
            raise ValueError(f"Unsupported 3D audio shape: {x.shape}")

    else:
        raise ValueError(f"Unsupported audio tensor shape: {x.shape}")

    assert x.ndim == 2, f"Audio tensor must be 2D, got {x.shape}"
    return x

