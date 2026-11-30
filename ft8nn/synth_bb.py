"""Batched, on-the-fly FT8 training data at 200 Hz complex baseband (torch, runs on MPS/CPU).

Matches frontend.Baseband.downsample(): same 16 s buffer (3200 samples), same frequency mask and
taper, same noise normalisation (in-band DFT-bin noise variance = NBB/(hi-lo) = 3.2).
SNR convention: WSJT-X 2500 Hz reference bandwidth.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from . import frontend as fe
from . import ft8

NBB = fe.NBB
SPS = fe.SPS_BB
START0 = int(ft8.NOMINAL_START * fe.FS_BB)  # nominal symbol-0 sample (100)
_LO = -int(round(1.5 * ft8.TONE_SPACING / fe.DF_FULL))  # -150
_HI = int(round(8.5 * ft8.TONE_SPACING / fe.DF_FULL))  # 850
NOISE_VAR = NBB / (_HI - _LO)  # 3.2
# |a|^2 per unit SNR. The real front end zero-pads 15 s -> 16 s before estimating the noise PSD,
# which dilutes the estimate by NFFT_FULL/SLOT_SAMPLES (+0.28 dB); mirror that here.
SIG_POW_PER_SNR = 2500.0 * NOISE_VAR / fe.FS_BB * fe.NFFT_FULL / ft8.SLOT_SAMPLES


def band_mask(device):
    k = np.arange(_LO, _HI)
    w = np.ones(len(k))
    t = 0.5 * (1 - np.cos(np.pi * np.arange(101) / 100))
    w[:101] = t
    w[-101:] = t[::-1]
    m = np.zeros(NBB)
    m[k % NBB] = w
    return torch.tensor(m, dtype=torch.float32, device=device)


def _pulse(device):
    p = ft8._gfsk_pulse(2.0, (np.arange(3 * SPS) - 1.5 * SPS) / SPS)
    return torch.tensor(p, dtype=torch.float32, device=device).view(1, 1, -1)


def gfsk_baseband(tones, f0, drift, device):
    """tones (B,79) long, f0 (B,) Hz, drift (B,) Hz/s -> complex64 (B, 79*32), unit amplitude."""
    B = tones.shape[0]
    t = tones.float()
    t_ext = torch.cat([t[:, :1], t, t[:, -1:]], 1).unsqueeze(1)  # (B,1,81)
    dphi = torch.nn.functional.conv_transpose1d(t_ext, _pulse(device), stride=SPS)[:, 0, 2 * SPS : 2 * SPS + 79 * SPS]
    dphi = dphi * (2 * math.pi / SPS)
    n = torch.arange(79 * SPS, device=device, dtype=torch.float32)
    tsec = n / fe.FS_BB
    finst = f0[:, None] + drift[:, None] * tsec[None, :]
    dphi = dphi + 2 * math.pi * finst / fe.FS_BB
    phi = torch.cumsum(dphi, 1) - dphi  # phi[0]=0
    nr = SPS // 8
    env = torch.ones(79 * SPS, device=device)
    r = 0.5 * (1 - torch.cos(math.pi * torch.arange(nr, device=device) / nr))
    env[:nr] = r
    env[-nr:] = r.flip(0)
    return torch.polar(env.expand(B, -1).contiguous(), phi)


def doppler_fading(B, n, fspread, device, gen=None):
    """Complex Gaussian fading (B,n), unit power, Gaussian Doppler spectrum width fspread (B,) Hz.
    Rows with fspread==0 get 1."""
    nfft = 1 << int(math.ceil(math.log2(n)))
    f = torch.fft.fftfreq(nfft, 1 / fe.FS_BB, device=device)
    fs_ = fspread.clamp(min=1e-3)[:, None]
    shape = torch.exp(-((f[None, :] / (0.5 * fs_)) ** 2))
    x = torch.complex(torch.randn(B, nfft, device=device), torch.randn(B, nfft, device=device)) * shape.sqrt()
    y = torch.fft.ifft(x)[:, :n]
    y = y / y.abs().pow(2).mean(1, keepdim=True).sqrt()
    return torch.where((fspread > 0)[:, None], y, torch.ones_like(y))


@dataclass
class ChannelCfg:
    snr_lo: float = -27.0
    snr_hi: float = -14.0
    df_sigma: float = 0.25  # residual freq error after fine sync, Hz
    df_wide_p: float = 0.15  # prob. of a wide freq error (sync at very low SNR)
    df_wide: float = 1.2
    dt_sigma: float = 1.0  # residual timing error, samples at 200 Hz
    drift_p: float = 0.2
    drift_max: float = 0.15  # Hz/s
    fade_p: float = 0.5
    fspread_max: float = 2.5  # Hz
    rician_p: float = 0.3  # fraction of fading cases with a specular component
    qrm_p: float = 0.35  # prob. of an interfering FT8 signal in-band
    qrm_rel_db: tuple = (-6.0, 20.0)  # interferer power relative to wanted
    random_data: bool = True  # random data tones (labels are bits of tones), not codewords
    strong_p: float = 0.0  # fraction of samples drawn from the strong-signal range instead
    strong_hi: float = 25.0  # strong range is [snr_hi, strong_hi]
    qrm_max: int = 1  # up to this many interferers (each further one with prob. qrm_p again)
    qrm_off: tuple = (8.0, 60.0)  # |frequency offset| range of interferers, Hz
    qrm_dt: int = 150  # max interferer time offset, baseband samples (+-0.75 s)
    gainstep_p: float = 0.0  # prob. of an abrupt level change mid-frame (deep QSB, AGC, TX power)
    gainstep_db: float = 30.0  # max |step|, dB
    burst_p: float = 0.0  # prob. of a noise/interference burst covering part of the frame
    burst_db: tuple = (10.0, 30.0)  # burst power above the noise floor, dB
    burst_len: tuple = (0.5, 5.0)  # burst duration, s
    real_noise_p: float = 0.0  # prob. of real receiver noise (make_batch noise_bank) instead of Gaussian noise
    trunc_p: float = 0.0  # prob. that the audio stops mid-frame (an early pass: WSJT-X asks at ~11.8 s)
    trunc_sym: tuple = (55.0, 79.0)  # where it stops, in symbols after symbol 0 (11.8 s cut, DT -0.5..2.5 s)
    multipath_p: float = 0.0  # prob. of 2-ray Watterson frequency-selective multipath fading
    multipath_delay_max: float = 0.6  # max 2nd-ray delay, baseband samples at 200 Hz (0.6 = 3.0 ms)
    costas_att_p: float = 0.0  # prob. of Costas-block attenuation (co-channel subtraction residual)
    costas_att_db: tuple = (3.0, 20.0)  # Costas attenuation range, dB
    neg_p: float = 0.0  # prob. of signal-absent / off-aligned ghost / wrong-Costas row (target bits = 0.5 -> LLR 0)
    neg_wrong_costas_p: float = 0.25  # fraction of neg rows carrying a random wrong-Costas 8-FSK signal
    tilt_p: float = 0.0  # prob. of passband spectral tilt or band-edge rolloff across the baseband window
    tilt_db: float = 12.0  # max linear spectral slope across 50 Hz FT8 passband, dB
    rolloff_frac: float = 0.3  # fraction of tilted rows using a steep band-edge filter skirt (<300/>2700 Hz)
    agc_p: float = 0.0  # prob. of smooth receiver AGC pumping / continuous QSB envelope on full passband
    agc_db: tuple = (4.0, 14.0)  # peak-to-centre AGC envelope swing range, dB
    agc_hz: tuple = (0.2, 1.5)  # AGC envelope modulation frequency range, Hz


def v2_cfg():
    """Training distribution v2, built from real-recording failures: strong signals, close and multiple
    interferers, and sync errors matched to the semi-coherent fine sync."""
    return ChannelCfg(
        snr_lo=-27.0, snr_hi=-14.0, strong_p=0.3, strong_hi=25.0,
        df_sigma=0.08, df_wide_p=0.05, df_wide=0.5, dt_sigma=0.4,
        qrm_p=0.5, qrm_max=3, qrm_off=(0.0, 60.0), qrm_rel_db=(-10.0, 20.0),
        gainstep_p=0.15, burst_p=0.15,
    )


def v4_cfg():
    """Training distribution v4: v2 plus 2-ray HF multipath fading, slightly wider off-grid
    tolerance, and calibrated signal-absent / off-aligned ghost / wrong-Costas negative rows.
    (costas_att_p stays 0.0: attenuating Costas teaches the net to trust non-Costas tones and
    admits osd0/osd_ap0 false decodes.)"""
    return ChannelCfg(
        snr_lo=-27.0, snr_hi=-14.0, strong_p=0.3, strong_hi=25.0,
        df_sigma=0.08, df_wide_p=0.08, df_wide=0.8, dt_sigma=0.4,
        qrm_p=0.5, qrm_max=3, qrm_off=(0.0, 60.0), qrm_rel_db=(-10.0, 20.0),
        gainstep_p=0.15, burst_p=0.15,
        multipath_p=0.25, multipath_delay_max=0.6,
        costas_att_p=0.0,
        neg_p=0.05, neg_wrong_costas_p=0.25,
    )


def v5_cfg():
    """Training distribution v5: v4 plus passband spectral tilt / band-edge rolloff (KiwiSDR
    <300 / >2700 Hz filter skirts), smooth receiver AGC pumping across the full passband, wider
    2-ray HF multipath (up to 4.0 ms), and slightly stronger negative-row calibration (applied
    under tilted/AGC-pumped noise as well)."""
    return ChannelCfg(
        snr_lo=-27.0, snr_hi=-14.0, strong_p=0.3, strong_hi=25.0,
        df_sigma=0.08, df_wide_p=0.08, df_wide=0.8, dt_sigma=0.4,
        qrm_p=0.5, qrm_max=3, qrm_off=(0.0, 60.0), qrm_rel_db=(-10.0, 20.0),
        gainstep_p=0.15, burst_p=0.15,
        multipath_p=0.35, multipath_delay_max=0.8,
        costas_att_p=0.0,
        neg_p=0.06, neg_wrong_costas_p=0.25,
        tilt_p=0.25, tilt_db=12.0, rolloff_frac=0.3,
        agc_p=0.20, agc_db=(4.0, 14.0), agc_hz=(0.2, 1.5),
    )


def _interferers(q, amp, cfg, U, device, neg=None):
    """Signal buffer (B, NBB) holding one random FT8 interferer for rows where q is True."""
    B = q.shape[0]
    out = torch.zeros(B, NBB, dtype=torch.complex64, device=device)
    nq = int(q.sum())
    qt = np.random.randint(0, 8, size=(nq, 79))
    for p in ft8.SYNC_POS:
        qt[:, p : p + 7] = ft8.COSTAS
    side = torch.where(torch.rand(nq, device=device) < 0.5, -1.0, 1.0)
    qf = side * U(cfg.qrm_off[0], cfg.qrm_off[1], nq)
    qshift = torch.randint(-cfg.qrm_dt, cfg.qrm_dt + 1, (nq,), device=device)
    if neg is not None:
        # On signal-absent negative rows, cover wide off-time ghosts (up to +-3 s = +-600 samples)
        # and guarantee interferers stay off-aligned (|df| >= 4 Hz or |dt| >= 12 samples = 0.06 s).
        neg_q = neg[q]
        if neg_q.any():
            wide_t = neg_q & (torch.rand(nq, device=device) < 0.5)
            qshift = torch.where(wide_t, torch.randint(-600, 601, (nq,), device=device), qshift)
            bad = neg_q & (qf.abs() < 4.0) & (qshift.abs() < 12)
            if bad.any():
                push_f = bad & (torch.rand(nq, device=device) < 0.5)
                push_t = bad & ~push_f
                hi_f = max(4.5, cfg.qrm_off[1])
                qf = torch.where(push_f, side * U(4.0, hi_f, nq), qf)
                tsign = torch.where(torch.rand(nq, device=device) < 0.5, -1, 1)
                qshift = torch.where(push_t, tsign * torch.randint(12, 601, (nq,), device=device), qshift)
    qw = gfsk_baseband(torch.tensor(qt, device=device), qf, torch.zeros(nq, device=device), device)
    qamp = amp[q] * 10 ** (U(*cfg.qrm_rel_db, nq) / 20)
    qph = torch.polar(torch.ones(nq, device=device), U(0, 2 * math.pi, nq))
    buf = torch.zeros(nq, NBB, dtype=torch.complex64, device=device)
    buf[:, START0 : START0 + qw.shape[1]] = (qamp * qph)[:, None] * qw
    idx = (torch.arange(NBB, device=device)[None, :] - qshift[:, None]) % NBB
    out[q] = torch.gather(buf, 1, idx)
    return out


def make_batch(B, cfg: ChannelCfg, device, snr=None, payload_bits=None, noise_bank=None):
    """Returns (y (B,3200) complex64 baseband, bits (B,174) float, snr (B,), tones (B,79)).

    If payload_bits (B,77) is given, transmits real FT8 codewords for those payloads.
    noise_bank: (N, 3200) complex64 segments of real receiver noise (tools/make_noise_bank.py); with probability
    cfg.real_noise_p a row gets a random segment in place of the Gaussian noise and bursts. The segments come from
    the decoder's own baseband conversion, so they already have the band mask and the noise scaling.
    """
    if payload_bits is not None:
        cws = np.stack([ft8.encode77(p)[0] for p in payload_bits])
        tones = np.stack([ft8.codeword_to_tones(c) for c in cws])
        bits = cws
    elif cfg.random_data:
        vals = np.random.randint(0, 8, size=(B, 58))
        tones = np.zeros((B, 79), np.int64)
        for p in ft8.SYNC_POS:
            tones[:, p : p + 7] = ft8.COSTAS
        tones[:, ft8.DATA_POS] = ft8.GRAY[vals]
        bits = np.stack([(vals >> 2) & 1, (vals >> 1) & 1, vals & 1], -1).reshape(B, 174)
    else:
        payload = np.random.randint(0, 2, (B, 77), dtype=np.uint8)
        return make_batch(B, cfg, device, snr, payload, noise_bank)
    tones_t = torch.tensor(tones, device=device)
    bits_t = torch.tensor(bits, dtype=torch.float32, device=device)

    def U(lo, hi, n=B):
        return lo + (hi - lo) * torch.rand(n, device=device)

    if snr is None:
        snr = U(cfg.snr_lo, cfg.snr_hi)
        if cfg.strong_p > 0:
            snr = torch.where(torch.rand(B, device=device) < cfg.strong_p, U(cfg.snr_hi, cfg.strong_hi), snr)
    elif not torch.is_tensor(snr):
        snr = torch.full((B,), float(snr), device=device)

    df = torch.randn(B, device=device) * cfg.df_sigma
    wide = torch.rand(B, device=device) < cfg.df_wide_p
    df = torch.where(wide, U(-cfg.df_wide, cfg.df_wide), df)
    drift = torch.where(torch.rand(B, device=device) < cfg.drift_p, U(-cfg.drift_max, cfg.drift_max), torch.zeros(B, device=device))
    w = gfsk_baseband(tones_t, df, drift, device)

    # fading: Rayleigh or Rician with Gaussian Doppler spectrum (+ optional 2-ray Watterson multipath)
    fspread = torch.where(torch.rand(B, device=device) < cfg.fade_p, U(0.05, cfg.fspread_max), torch.zeros(B, device=device))
    mp = None
    if cfg.multipath_p > 0:
        mp = torch.rand(B, device=device) < cfg.multipath_p
        if mp.any():
            fspread = torch.where(mp & (fspread == 0), U(0.1, cfg.fspread_max), fspread)
    g = doppler_fading(B, w.shape[1], fspread, device)
    K = torch.where(torch.rand(B, device=device) < cfg.rician_p, U(0.5, 5.0), torch.zeros(B, device=device))
    los = torch.sqrt(K / (K + 1))[:, None]
    g = torch.where((fspread > 0)[:, None], los + torch.sqrt(1 / (K + 1))[:, None] * g, g)
    gw = g * w
    if mp is not None and mp.any():
        n_mp = int(mp.sum())
        g2 = doppler_fading(n_mp, w.shape[1], fspread[mp], device)
        delay = U(0.1, cfg.multipath_delay_max, n_mp)
        n_w = w.shape[1]
        nfft_w = 1 << int(math.ceil(math.log2(n_w + 8)))
        kw = torch.fft.fftfreq(nfft_w, device=device) * nfft_w
        W2 = torch.fft.fft(w[mp], n=nfft_w)
        w2 = torch.fft.ifft(W2 * torch.polar(torch.ones_like(kw), -2 * math.pi * kw / nfft_w * delay[:, None]))[:, :n_w]
        gw = gw.clone()
        gw[mp] = (g[mp] * w[mp] + g2 * w2) / math.sqrt(2.0)
    if cfg.gainstep_p > 0:
        # abrupt level change at a random point: level before/after differ by up to gainstep_db,
        # normalised so the frame-average power still matches the nominal SNR
        st = torch.rand(B, device=device) < cfg.gainstep_p
        k = (U(0.1, 0.9) * w.shape[1]).long()
        step = 10 ** (U(-cfg.gainstep_db, cfg.gainstep_db) / 20)
        n = torch.arange(w.shape[1], device=device)[None, :]
        env = torch.where(n < k[:, None], torch.ones_like(step)[:, None], step[:, None])
        env = env / env.pow(2).mean(1, keepdim=True).sqrt()
        gw = torch.where(st[:, None], gw * env, gw)
    phase = torch.polar(torch.ones(B, device=device), U(0, 2 * math.pi))
    amp = torch.sqrt(SIG_POW_PER_SNR * 10 ** (snr / 10))
    sig = (amp * phase)[:, None] * gw
    if cfg.costas_att_p > 0:
        # partial/heavy Costas cancellation from co-channel subtraction while data symbols survive
        ca = torch.rand(B, device=device) < cfg.costas_att_p
        if ca.any():
            att = 10 ** (-U(*cfg.costas_att_db, int(ca.sum())) / 20)
            cmask = torch.zeros(w.shape[1], dtype=torch.bool, device=device)
            for p in ft8.SYNC_POS:
                cmask[p * SPS : (p + 7) * SPS] = True
            sig = sig.clone()
            sig[ca] = torch.where(cmask[None, :], sig[ca] * att[:, None], sig[ca])
    neg = None
    if cfg.neg_p > 0 and payload_bits is None:
        neg = torch.rand(B, device=device) < cfg.neg_p
        if neg.any():
            sig = torch.where(neg[:, None], torch.zeros_like(sig), sig)
            bits_t = torch.where(neg[:, None], torch.full_like(bits_t, 0.5), bits_t)
            if cfg.neg_wrong_costas_p > 0:
                # Wrong-Costas non-FT8 8-FSK signals (e.g. unaligned modes, random tones in sync slots)
                wc = neg & (torch.rand(B, device=device) < cfg.neg_wrong_costas_p)
                if wc.any():
                    n_wc = int(wc.sum())
                    wt = torch.tensor(np.random.randint(0, 8, size=(n_wc, 79)), device=device)
                    wdf = U(-2.0, 2.0, n_wc)
                    ww = gfsk_baseband(wt, wdf, torch.zeros(n_wc, device=device), device)
                    wsnr = U(-18.0, 15.0, n_wc)
                    wamp = torch.sqrt(SIG_POW_PER_SNR * 10 ** (wsnr / 10))
                    wph = torch.polar(torch.ones(n_wc, device=device), U(0, 2 * math.pi, n_wc))
                    sig = sig.clone()
                    sig[wc] = (wamp * wph)[:, None] * ww

    y = torch.zeros(B, NBB, dtype=torch.complex64, device=device)
    y[:, START0 : START0 + w.shape[1]] = sig

    # interferers: other FT8 signals, offset in freq/time, possibly much stronger
    active = torch.ones(B, dtype=torch.bool, device=device)
    for _ in range(cfg.qrm_max):
        active = active & (torch.rand(B, device=device) < cfg.qrm_p)
        if not active.any():
            break
        y = y + _interferers(active, amp, cfg, U, device, neg=neg)

    real = None
    if noise_bank is not None and cfg.real_noise_p > 0:
        real = torch.rand(B, device=device) < cfg.real_noise_p
    noise = torch.complex(torch.randn(B, NBB, device=device), torch.randn(B, NBB, device=device)) * math.sqrt(NOISE_VAR / 2)
    if cfg.burst_p > 0:
        # burst of extra noise over part of the frame (static crash, splatter, a keyed-up neighbour)
        bu = torch.rand(B, device=device) < cfg.burst_p
        ln = (U(*cfg.burst_len) * fe.FS_BB).long()
        b0 = START0 + (U(0, 1) * (79 * SPS)).long() - ln // 2
        n = torch.arange(NBB, device=device)[None, :]
        inside = (n >= b0[:, None]) & (n < (b0 + ln)[:, None]) & bu[:, None]
        boost = 10 ** (U(*cfg.burst_db) / 20)[:, None]
        noise = torch.where(inside, noise * boost, noise)
    if real is not None:
        noise = torch.where(real[:, None], torch.zeros_like(noise), noise)
    y = y + noise

    # timing error (fractional) + band mask in frequency domain
    tau = torch.randn(B, device=device) * cfg.dt_sigma
    k = torch.fft.fftfreq(NBB, device=device) * NBB
    Y = torch.fft.fft(y) * band_mask(device)[None, :]
    Y = Y * torch.polar(torch.ones_like(k), -2 * math.pi * k / NBB * tau[:, None].float())
    y = torch.fft.ifft(Y)
    if real is not None and real.any():
        pick = np.random.randint(0, len(noise_bank), int(real.sum()))
        y[real] = y[real] + torch.from_numpy(np.asarray(noise_bank[np.sort(pick)])).to(device)
    if cfg.tilt_p > 0:
        # Passband spectral tilt (linear dB slope) or steep band-edge rolloff (KiwiSDR <300 / >2700 Hz skirts)
        # applied consistently to the whole received passband (signal + QRM + noise, including negative rows).
        tl = torch.rand(B, device=device) < cfg.tilt_p
        if tl.any():
            n_tl = int(tl.sum())
            f_hz = torch.fft.fftfreq(NBB, 1.0 / fe.FS_BB, device=device)  # (-100..+100 Hz)
            fc = 3.5 * ft8.TONE_SPACING  # 21.875 Hz, centre of the 8 FT8 tones (0..43.75 Hz)
            in_tones = (f_hz >= -3.125) & (f_hz <= 7.5 * ft8.TONE_SPACING)
            slope = U(-cfg.tilt_db, cfg.tilt_db, n_tl)
            gain_db = slope[:, None] * ((f_hz[None, :] - fc) / 50.0)
            is_roll = torch.rand(n_tl, device=device) < cfg.rolloff_frac
            if is_roll.any():
                low_edge = torch.rand(n_tl, device=device) < 0.5
                f_cut = torch.where(low_edge, U(0.0, 22.0, n_tl), U(22.0, 44.0, n_tl))
                steep = U(20.0, 40.0, n_tl) / 25.0  # dB per Hz outside f_cut
                dist = torch.where(
                    low_edge[:, None],
                    (f_cut[:, None] - f_hz[None, :]).clamp(min=0.0),
                    (f_hz[None, :] - f_cut[:, None]).clamp(min=0.0),
                )
                roll_db = -(steep[:, None] * dist).clamp(max=24.0)
                gain_db = torch.where(is_roll[:, None], roll_db, gain_db)
            H = 10.0 ** (gain_db.clamp(-24.0, 24.0) / 20.0)
            H = H / H[:, in_tones].pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-4)
            Y_tl = torch.fft.fft(y[tl]) * H * band_mask(device)[None, :]
            y = y.clone()
            y[tl] = torch.fft.ifft(Y_tl)
    if cfg.agc_p > 0:
        # Smooth receiver AGC pumping / continuous QSB envelope across the entire passband (signal + noise)
        ag = torch.rand(B, device=device) < cfg.agc_p
        if ag.any():
            n_ag = int(ag.sum())
            t = torch.arange(NBB, device=device, dtype=torch.float32) / fe.FS_BB
            f1 = U(*cfg.agc_hz, n_ag)[:, None]
            f2 = U(*cfg.agc_hz, n_ag)[:, None]
            p1 = U(0.0, 2 * math.pi, n_ag)[:, None]
            p2 = U(0.0, 2 * math.pi, n_ag)[:, None]
            wave = 0.65 * torch.sin(2 * math.pi * f1 * t[None, :] + p1) + 0.35 * torch.sin(2 * math.pi * f2 * t[None, :] + p2)
            wave = wave / wave.abs().amax(dim=1, keepdim=True).clamp(min=1e-4)
            amp_db = U(*cfg.agc_db, n_ag)[:, None]
            env = 10.0 ** (amp_db * wave / 20.0)
            env = env / env.pow(2).mean(1, keepdim=True).sqrt()
            y = y.clone()
            y[ag] = y[ag] * env
    if cfg.trunc_p > 0:
        # the audio ends at a random point of the frame and is zero after it, as the decoder sees an early pass;
        # the band mask again, because the front end's band selection also rings at the cut
        cut = torch.rand(B, device=device) < cfg.trunc_p
        end = (START0 + tau + U(*cfg.trunc_sym) * SPS).long()
        n = torch.arange(NBB, device=device)[None, :]
        yc = torch.fft.ifft(torch.fft.fft(torch.where(n < end[:, None], y, torch.zeros_like(y))) * band_mask(device)[None, :])
        y = torch.where(cut[:, None], yc, y)
    return y, bits_t, snr, tones_t
