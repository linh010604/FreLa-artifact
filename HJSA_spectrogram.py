import os
import argparse
import numpy as np
import torch
import torchaudio
from audioseal import AudioSeal
import wavmark
import yaml
# from TimbreWatermarking.watermarking_model.model.conv2_mel_modules import Decoder

from tqdm import tqdm
import fnmatch
import torch.nn.functional as F
import torchaudio.transforms as T
import csv
from art.estimators.classification import PyTorchClassifier
from hop_skip_jump import HopSkipJump


def parse_arguments():
    parser = argparse.ArgumentParser(description="Audio Watermarking with WavMark")
    parser.add_argument("--testset_size", type=int, default=200, help="Number of samples from the test set to process")
    parser.add_argument("--encode", action="store_true", help="Run the encoding process before decoding")
    parser.add_argument("--length", type=int, default=5*16000, help="Length of the audio samples")

    parser.add_argument("--gpu", type=int, default=0, help="GPU device index to use")
    parser.add_argument("--save_pert", action="store_true", help="If set, saves the perturbed waveform")
    
    parser.add_argument("--query_budget", type=int, default=10000, help="Query budget for the attack")
    parser.add_argument("--blackbox_folder", type=str, default="HSJ_spectrogram", help="Folder to save the blackbox attack results")
   
    parser.add_argument("--max_iter", type=int, default=1, help="Maximum number of iterations for the attack")
    parser.add_argument("--max_eval", type=int, default=1000, help="Maximum number of evaluations for estimating gradient")
    parser.add_argument("--init_eval", type=int, default=100, help="Initial number of evaluations for estimating gradient")

    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for the attack")
    parser.add_argument("--tau", type=float, default=0.83, help="Threshold for the detector")
    parser.add_argument("--norm", type=str, default='linf', help="Norm for the attack")
    parser.add_argument("--attack_bitstring", action="store_true", help="If set, perturb the bitstring instead of the detection probability")
    parser.add_argument("--attack_type", type=str, default='both', choices=['amplitude','phase','both'], help="Type of attack")
    parser.add_argument("--model", type=str, default='', choices=['audioseal', 'wavmark', 'frela_shift'], help="Model to be attacked")
    parser.add_argument("--data", type=str, default=None,
                        help="LibriSpeech folder. If set, clips are drawn exactly as in eval_tables_v2 "
                             "(same seed) and watermarked on the fly with a random 16-bit message; "
                             "otherwise pre-watermarked .wav files are read from the old output folders.")
    parser.add_argument("--output_root", type=str, default="outputs", help="Root folder for attack outputs")
    parser.add_argument("--n_bands", type=int, default=4, help="bands for --model frela_shift")
    parser.add_argument("--thresholds", type=str, default=None,
                        help="thresholds.json from eval_tables_v2; sets --tau to the calibrated "
                             "threshold of the attacked method at --fpr")
    parser.add_argument("--fpr", type=str, default="0.01")

    print("Arguments: ", parser.parse_args())
    return parser.parse_args()

def api_visqol():
    try: 
        from visqol import visqol_lib_py
        from visqol.pb2 import visqol_config_pb2
        from visqol.pb2 import similarity_result_pb2
        config = visqol_config_pb2.VisqolConfig()
        config.audio.sample_rate = 16000
        config.options.use_speech_scoring = True
        svr_model_path = "lattice_tcditugenmeetpackhref_ls2_nl60_lr12_bs2048_learn.005_ep2400_train1_7_raw.tflite"
        config.options.svr_model_path = os.path.join(
            os.path.dirname(visqol_lib_py.__file__), "model", svr_model_path)
        api = visqol_lib_py.VisqolApi()
        api.Create(config)
        return api
    except ImportError:
        print("VISQOL library is not installed. VISQOL evaluation will be skipped.")
        return None

class logger():
    def __init__(self, filename, raw, idx):
        self.visqol = api_visqol()
        self.raw = raw
        self.best_l2 = 1000
        self.best_linf = 1000
        self.best_acc = 1
        self.best_snr = -1000
        self.best_visqol = -1
        self.idx = idx
        file_exists = os.path.exists(filename)
        self.log = open(filename, 'a' if file_exists else 'w')
        if not file_exists:
            # Write the title only if the file does not exist
            self.log.write('idx,query,l2,linf,acc,snr,best_l2,best_linf,best_acc,best_snr,best_visqol\n')

    def evaluate(self, spectrogram, query, acc, transform):
        if_better = False
        l2 = np.linalg.norm(spectrogram - self.raw)
        linf = np.max(np.abs(spectrogram - self.raw))
        spectrogram = torch.tensor(spectrogram, dtype=torch.float32).to(transform.spectrogram.device)
        signal = transform.spectrogram2signal(spectrogram)
        snr = float(10 * torch.log10(torch.mean(transform.signal ** 2) / torch.mean((transform.signal-signal) ** 2)))
        # visqol_score = self.visqol.Measure(np.array(transform.signal.squeeze().detach().cpu(), dtype=np.float64), np.array(signal.squeeze().detach().cpu(), dtype=np.float64)).moslqo
        if l2 < self.best_l2:
            self.best_l2 = l2
        if linf < self.best_linf:
            self.best_linf = linf
        if acc < self.best_acc:
            self.best_acc = acc
        # if visqol_score > self.best_visqol:
        #     self.best_visqol = visqol_score 
        #     if_better = True
        if snr >= self.best_snr:
            self.best_snr = snr
        # plain floats: a tensor here prints as "tensor(x, device=...)", which contains a comma
        self.log.write(f'{self.idx},{float(query)},{float(l2)},{float(linf)},{float(acc)},{snr},'
                       f'{float(self.best_l2)},{float(self.best_linf)},{float(self.best_acc)},'
                       f'{float(self.best_snr)},{float(self.best_visqol)}\n')
        self.log.flush()
        return if_better


def _polar(amp, phase):
    # amp * exp(1j*phase) built from real ops: complex exp/mul on CUDA goes through
    # runtime-compiled (jiterator) kernels, which fail with "CUDA driver error: invalid argument"
    # on some driver/GPU setups.
    return torch.complex(amp * torch.cos(phase), amp * torch.sin(phase))


class signal22spectrogram:
    def __init__(self, signal, low_frequency, high_frequency, device, attack_type):
        self.signal = signal
        self.attack_type = attack_type
        self.sig2spec = T.Spectrogram(n_fft=400, power=None).to(device)
        self.spec2sig = T.InverseSpectrogram(n_fft=400).to(device)
        self.spectrogram = self.sig2spec(signal)
        self.amplitude = torch.abs(self.spectrogram)
        self.phase = torch.angle(self.spectrogram)
        self.lf = low_frequency
        self.hf = high_frequency
        self.attack_shape = self.spectrogram[...,low_frequency:high_frequency,:].shape
        self.length = signal.shape[-1]
        '''attack boundary'''
    def signal2spectrogram(self, signal): # [1,length]->[2 or 1,freq,length]
        spectro_complex = self.sig2spec(signal)
        spectro_amplitude = torch.abs(spectro_complex)
        spectro_phase = torch.angle(spectro_complex)
        if self.attack_type == 'amplitude':
            return spectro_amplitude[...,self.lf:self.hf,:]
        elif self.attack_type == 'phase':
            return spectro_phase[...,self.lf:self.hf,:]
        elif self.attack_type == 'both':
            return torch.cat([spectro_amplitude, spectro_phase], dim=0)[...,self.lf:self.hf,:]

    def spectrogram2signal(self, spectrogram): # [2,freq,length]->[1,length]
        spectrogram = spectrogram.squeeze()
        if self.attack_type == 'both':
            padding_amp = self.amplitude
            padding_amp[...,self.lf:self.hf,:] = spectrogram[0]
            padding_phase = self.phase
            padding_phase[...,self.lf:self.hf,:] = spectrogram[1]
            spectro_complex = _polar(padding_amp, padding_phase)
        elif self.attack_type == 'amplitude':
            padding_amp = self.amplitude
            padding_amp[...,self.lf:self.hf,:] = spectrogram
            spectro_complex = _polar(padding_amp, self.phase)
        elif self.attack_type == 'phase':
            padding_phase = self.phase
            padding_phase[...,self.lf:self.hf,:] = spectrogram
            spectro_complex = _polar(self.amplitude, padding_phase)
        signal = self.spec2sig(spectro_complex, self.length)
        return signal


# Define a wrapper for the watermark detector to fit into the HopSkipJump interface
class WatermarkDetectorWrapper(PyTorchClassifier):
    def __init__(self, model, message, detector_type, on_bitstring, transform, th, input_size, model_type, device):
        super(WatermarkDetectorWrapper, self).__init__(model=model,
        input_shape=input_size, nb_classes=2, channels_first=True,loss=None)
        self._device = device
        self.message = message.to(self._device)
        self.detector_type = detector_type
        self.th = th
        self.on_bitstring = None # on_bitstring
        self.transform = transform
        self.n_bands = 4  # frela_shift only; set from --n_bands after construction
        self.model.to(self._device)
        # if model_type == 'timbre':
        #     self.predict = self.predict_timbre
        #     self.bwacc = self.bwacc_timbre
        if model_type == 'wavmark':
            self.predict = self.predict_wavmark
            self.bwacc = self.bwacc_wavmark
        elif model_type == 'audioseal':
            self.predict = self.predict_audioseal
            self.bwacc = self.bwacc_audioseal
        elif model_type == 'frela':
            self.predict = self.predict_frela
            self.bwacc = self.bwacc_frela
        elif model_type == 'frela_shift':
            self.predict = self.predict_frela_shift
            self.bwacc = self.bwacc_frela_shift

    def bwacc_frela_shift(self, signal):  # signal: tensor [1,T] on gpu
        # same score as eval_tables_v2.FreLaMethod: max over per-band (down-shifted) and full-band probs
        return frela_shift_score(self.model, signal.view(1, 1, -1), self.n_bands)

    def predict_frela_shift(self, spectrogram, batch_size=1):
        spectrogram = torch.tensor(spectrogram).to(device=self._device)
        signal = self.transform.spectrogram2signal(spectrogram)
        return self.our_conversion_logic_binary(self.bwacc_frela_shift(signal))

    def predict_frela(self, spectrogram, batch_size=1):# signal is np.array
        spectrogram = torch.tensor(spectrogram).to(device=self._device)
        signal = self.transform.spectrogram2signal(spectrogram)
        results, msgs_decoded = self.model.detect(signal.unsqueeze(0))
        # Aggregate results across bands
        max_result = max(results)
        # print(results, max_result)
        # For simplicity, take the first non-None message decoded
        msg_decoded = None
        for msg in msgs_decoded:
            if msg is not None:
                msg_decoded = msg
                break
        if self.on_bitstring:
            return self.our_conversion_logic(msg_decoded)
        else:
            return self.our_conversion_logic_binary(max_result)
        
    def bwacc_frela(self, signal): #signal is tensor on gpu
        results, msgs_decoded = self.model.detect(signal.unsqueeze(0))
        max_result = max(results)
        msg_decoded = None
        # print(results, max_result)
        return max_result
        for msg in msgs_decoded:
            if msg is not None:
                msg_decoded = msg
                break
        if self.on_bitstring:
            if msg_decoded is None:
                return 0
            else: 
                msg_decoded = torch.tensor(msg_decoded, dtype=torch.int).to(self.message.device)
                bit_acc = 1-torch.sum(torch.abs(msg_decoded-self.message))/self.message.shape[0]
                return bit_acc.item()
        else:
            return max_result

    def predict_audioseal(self, spectrogram, batch_size=1):# signal is np.array
        spectrogram = torch.tensor(spectrogram).to(device=self._device)
        signal = self.transform.spectrogram2signal(spectrogram)
        result, msg_decoded = self.model.detect_watermark(signal.unsqueeze(0), 16000)
        if self.on_bitstring:
            return self.our_conversion_logic(msg_decoded)
        else:
            return self.our_conversion_logic_binary(result)

    def bwacc_audioseal(self, signal): #signal is tensor on gpu
        result, msg_decoded = self.model.detect_watermark(signal.unsqueeze(0), 16000)
        if self.on_bitstring:
            if msg_decoded is None:
                return 0
            else: 
                msg_decoded = torch.tensor(msg_decoded, dtype=torch.int).to(self.message.device)
                bit_acc = 1-torch.sum(torch.abs(msg_decoded-self.message))/self.message.shape[0]
                return bit_acc.item()
        else:
            return result
    
    def predict_wavmark(self, spectrogram, batch_size=1): # spectrogram is np.array
        spectrogram = torch.tensor(spectrogram).to(device=self._device)
        signal = self.transform.spectrogram2signal(spectrogram)
        signal = signal.squeeze(0).detach().cpu().numpy()
        payload, info = wavmark.decode_watermark(self.model, signal)
        return self.our_conversion_logic(payload)

    def bwacc_wavmark(self, signal):  #signal is tensor on gpu
        signal = signal.squeeze(0).detach().cpu().numpy()
        payload, info = wavmark.decode_watermark(self.model, signal)
        if payload is None:
            return 0
        else: 
            payload = torch.tensor(payload).to(self.message.device)
            min_len = min(payload.shape[0], self.message.shape[0])
            if min_len == 0:
                return 0
            # bit_acc = 1-torch.sum(torch.abs(payload-self.message))/self.message.shape[0]
            bit_acc = 1 - torch.sum(
                torch.abs(payload[:min_len] - self.message[:min_len])
            ) / min_len
            return bit_acc.item()

    # def predict_timbre(self, spectrogram, batch_size=1): # signal is np.array
    #     spectrogram = torch.tensor(spectrogram).to(device=self._device)
    #     signal = self.transform.spectrogram2signal(spectrogram)
    #     payload = self.model.test_forward(signal.unsqueeze(0)) # signal: [1,1,80000]
    #     message = self.message * 2 - 1
    #     payload = payload.to(message.device)
    #     bit_acc = (payload >= 0).eq(message >= 0).sum().float() / message.numel()
    #     if self.detector_type=='double-tailed':
    #         class_idx = torch.logical_or((bit_acc>=self.th), (bit_acc<=(1-self.th)))
    #     if self.detector_type=='single-tailed':
    #         class_idx = (bit_acc>=self.th)
    #     return np.array([[0,1]]) if class_idx else np.array([[1,0]])

    # def bwacc_timbre(self, signal):  #signal is tensor on gpu
    #     payload = self.model.test_forward(signal.unsqueeze(0)) # signal: [1,1,80000]
    #     message = self.message * 2 - 1
    #     payload = payload.to(message.device)
    #     bit_acc = (payload >= 0).eq(message >= 0).sum().float() / message.numel()
    #     return bit_acc
            
    def our_conversion_logic(self, payload):
        if payload is None:
            return np.array([[1,0]])# NOTE if result is None, then it is classified as 0, not detected
        else: 
            payload = torch.tensor(payload).to(self.message.device)
            min_len = min(payload.shape[0], self.message.shape[0])
            if min_len == 0:
                return 0
            bit_acc = 1-torch.sum(torch.abs(payload[:min_len]-self.message[:min_len]))/min_len
            if self.detector_type=='double-tailed':
                class_idx = torch.logical_or((bit_acc>=self.th), (bit_acc<=(1-self.th))).long()
            if self.detector_type=='single-tailed':
                class_idx = (bit_acc>=self.th).long()
            return np.array([[0,1]]) if class_idx else np.array([[1,0]])

    def our_conversion_logic_binary(self, bit_acc):
        if bit_acc is None:
            return np.array([[1,0]])# NOTE if result is None, then it is classified as 0, not detected
        else: 
            if self.detector_type=='double-tailed':
                class_idx = torch.logical_or((bit_acc>=self.th), (bit_acc<=(1-self.th)))
            if self.detector_type=='single-tailed':
                class_idx = (bit_acc>=self.th)
            return np.array([[0,1]]) if class_idx else np.array([[1,0]])


@torch.no_grad()
def frela_shift_score(det, y, n_bands=4):
    from frela_shift import _istft, _stft, _to_baseband, band_edges
    T = y.shape[-1]
    Y = _stft(y)
    probs = [float(det.detect_watermark(_istft(_to_baseband(Y, lo, hi), T), 16000)[0])
             for lo, hi in band_edges(n_bands)]
    probs.append(float(det.detect_watermark(y, 16000)[0]))
    return max(probs)


def watermarked_clips(args, device):
    """Same clips and messages as eval_tables_v2 (seed 0), watermarked on the fly."""
    from eval_tables_v2 import load_clips
    from frela_shift import embed_shifted
    gen = AudioSeal.load_generator("audioseal_wm_16bits").to(device).eval()
    for i, (cid, x) in enumerate(load_clips(args.data, args.testset_size, 0, args.length / 16000)):
        msg = torch.randint(0, 2, (1, 16), generator=torch.Generator().manual_seed(i)).to(device)
        x = x.to(device)
        with torch.no_grad():
            if args.model == 'frela_shift':
                wm, _ = embed_shifted(gen, x, 16000, message=msg, n_bands=args.n_bands)
            else:
                wm = x + gen.get_watermark(x, 16000, message=msg)
        yield cid, wm[..., :x.shape[-1]].view(1, -1), 16000


def initial_ad_samples(model, signal, query, tau):
    signal_power = torch.mean(signal ** 2)
    for noise_level in [30,25,20,17.5,15,12.5,10,7.5,5,2.5,0]:
        noise_power = signal_power / (10 ** (noise_level / 10))
        noise_std = torch.sqrt(noise_power)
        noise = torch.randn_like(signal) * noise_std
        adv_signal = signal + noise
        query = query + 1
        acc = model.bwacc(adv_signal)
        if acc <= tau:
            break
    snr = 10 * torch.log10(torch.mean(signal ** 2) / torch.mean(noise ** 2))
    print(f'detection probability: {acc}, snr: {snr:.3f}')
    return adv_signal, query
    

def decode_audio_files_perturb_blackbox(model, output_dir, args, device):
    save_path = os.path.join(output_dir, args.blackbox_folder)
    os.makedirs(save_path, exist_ok=True)
    if args.data:
        items = watermarked_clips(args, device)
    else:
        watermarked_files = [f for f in os.listdir(os.path.join(output_dir)) if fnmatch.fnmatch(f, '*.wav')]
        watermarked_files = sorted(watermarked_files)[:args.testset_size]
        items = ((f.split('_')[0] + '.wav', *torchaudio.load(os.path.join(output_dir, f)))
                 for f in watermarked_files)
    summary_file = os.path.join(save_path, f'{args.model}_tau{args.tau:.4f}_summary.csv')
    new_summary = not os.path.exists(summary_file)
    summary = open(summary_file, 'a')
    if new_summary:
        summary.write('idx,clean_wm_score,init_score,init_snr,init_queries,final_score,success,best_snr,queries\n')
    for idx, waveform, sample_rate in tqdm(items, total=args.testset_size,
                                           desc="Decoding Watermarks under blackbox attack"):
        '''waveform.shape = [1, T]'''
        waveform = waveform.to(device=next(model.parameters()).device)
        original_payload = torch.zeros(32, dtype=torch.int)
        transform = signal22spectrogram(waveform, 0, 201, device,args.attack_type)

        detector = WatermarkDetectorWrapper(model, original_payload, 'single-tailed', args.attack_bitstring, 
            transform, args.tau, model_type=args.model, input_size = transform.attack_shape, device=device)
        detector.n_bands = args.n_bands
        wm_score = float(detector.bwacc(waveform))
        adv_signal, num_queries = initial_ad_samples(detector, waveform, np.zeros((1)), args.tau)
        init_score = float(detector.bwacc(adv_signal))
        init_snr = float(10 * torch.log10(torch.mean(waveform ** 2) / torch.mean((adv_signal - waveform) ** 2)))
        init_queries = int(num_queries[0])
        # Initialize the HopSkipJump attack; 
        attack = HopSkipJump(classifier=detector, targeted=False, norm=args.norm, max_iter = args.max_iter,
                        max_eval=args.max_eval, init_eval=args.init_eval, batch_size=args.batch_size)
        watermarked_spectrogram = transform.signal2spectrogram(waveform).unsqueeze(0).detach().cpu().numpy()
        adv_spectrogram = transform.signal2spectrogram(adv_signal).unsqueeze(0).detach().cpu().numpy()
        adv_signal = adv_signal.detach().cpu().numpy()
        log = logger(filename=os.path.join(save_path, f'{args.model}_tau{args.tau}.csv'), raw=watermarked_spectrogram, idx=idx)
        acc = None
        while num_queries <= args.query_budget and num_queries >= 0:
            adv_spectrogram, num_queries = attack.generate(x=watermarked_spectrogram, x_adv_init = adv_spectrogram, num_queries_ls = num_queries, resume=True)
            print(f'num_queries: {num_queries}')
            # score the CURRENT adversarial example (the old code re-scored the initial noisy signal)
            cur = transform.spectrogram2signal(torch.tensor(adv_spectrogram.squeeze(0), dtype=torch.float).to(device))
            acc = float(detector.bwacc(cur.detach()))
            # best SNR is taken over adversarial examples only (score still <= tau)
            if acc <= args.tau and log.evaluate(spectrogram=adv_spectrogram, query=num_queries[0], acc=acc, transform=transform):
                print(f'idx: {idx}, query: {num_queries[0]}, acc: {acc:.3f}, snr: {log.best_snr:.1f}, visqol: {log.best_visqol:.3f}')
        
        final_score = float(acc) if acc is not None and num_queries[0] >= 0 else init_score
        # success: some example with score <= tau was found (HSJ starts only from one)
        success = int(init_score <= args.tau)
        best_snr = max(init_snr, float(log.best_snr)) if success else float('nan')
        summary.write(f'{idx},{wm_score:.4f},{init_score:.4f},{init_snr:.2f},{init_queries},'
                      f'{final_score:.4f},{success},{best_snr:.2f},{int(num_queries[0])}\n')
        summary.flush()
        acc = final_score

        torchaudio.save(os.path.join(save_path, 
        f"{idx}_tau{args.tau}_query{num_queries[0]}_snr{log.best_snr:.1f}_visqol{log.best_visqol:.2f}_acc{acc:.3f}.wav"),
        torch.tensor(adv_signal), sample_rate)


def main():
    args = parse_arguments()

    if args.norm == 'l2':
        args.norm = 2
    else:
        args.norm = np.inf
    
    np.random.seed(42)
    torch.manual_seed(42)
    if args.data and args.model not in ('audioseal', 'frela_shift'):
        raise SystemExit('--data (on-the-fly embedding) supports --model audioseal and frela_shift')
    if args.thresholds:
        import json
        key = {'frela_shift': f'frela_shift_B{args.n_bands}'}.get(args.model, args.model)
        if not os.path.isfile(args.thresholds):
            raise SystemExit(f'--thresholds file not found: {os.path.abspath(args.thresholds)} '
                             f'(eval_tables_v2 writes it to <out>/thresholds.json, e.g. '
                             f'results_libri/thresholds.json)')
        with open(args.thresholds) as f:
            thr = json.load(f)
        if key not in thr:
            raise SystemExit(f'{key!r} not in {args.thresholds}; available: {list(thr)}')
        if args.fpr not in thr[key]:
            raise SystemExit(f'FPR {args.fpr!r} not in {args.thresholds}[{key!r}]; '
                             f'available: {list(thr[key])}')
        args.tau = float(thr[key][args.fpr])
        print(f'tau = {args.tau:.4f} (calibrated, {key}, FPR {args.fpr})')

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')


    if args.model == 'audioseal':
        model = AudioSeal.load_detector("audioseal_detector_16bits").to(device=device)
        output_dir = os.path.join(args.output_root, 'AudioSeal')
        os.makedirs(output_dir, exist_ok=True)
    elif args.model == 'wavmark':
        model = wavmark.load_model().to(device)
        output_dir = os.path.join(args.output_root, 'WavMark/wavs')
        os.makedirs(output_dir, exist_ok=True)
    elif args.model == 'frela_shift':
        model = AudioSeal.load_detector("audioseal_detector_16bits").to(device=device).eval()
        output_dir = os.path.join(args.output_root, 'FreLa_shift')
        os.makedirs(output_dir, exist_ok=True)

    decode_audio_files_perturb_blackbox(model, output_dir, args, device)

if __name__ == "__main__":
    main()
