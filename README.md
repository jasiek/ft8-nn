# ft8nn — neural soft-demodulation FT8 decoder

`ft8nn` is a high-sensitivity FT8 decoder implemented as an embeddable C11 library (`libft8nn`), a drop-in external FT8 decoder sidecar for WSJT-X (`ft8nn_sidecar`), and a bit-matched Python/PyTorch reference and training pipeline.

Instead of replacing FT8's error-correcting code, `ft8nn` keeps FT8's exact **LDPC(174,91) + CRC-14** structure — preserving algebraic protection against false decodes — and replaces hand-crafted tone-energy soft metrics with **`SoftDemod`** (`models/v5`, `2.62M` parameters: 1-D conv stem + 6-layer Transformer, `d=192, h=6, ff=576`), which maps 200 Hz baseband complex symbol spectra directly into calibrated per-bit log-likelihood ratios (LLRs). Around the neural demodulator, the decoder runs:

- **4 decode-and-subtract passes** with exact `sin²`-shaped GFSK waveform reconstruction and interference cancellation;
- **Belief propagation (BP) + ordered-statistics decoding (OSD-2)**, with gated **OSD-3** fallback inside multi-constraint verified stages;
- **DT re-centring** for receivers with clock offset or packet drift, plus **SNR baseline estimation** matched to WSJT-X 3.0 (`±0.1 dB` median vs `jt9` across 80k shared decodes);
- **3-minute station context a-priori (`30..180 s`)** for standard and `i3=4` non-standard callsigns, **cross-slot soft LLR Chase combining (`30/60 s`)**, **full-codeword repeat & clear-winning successor correlation**, **co-channel collision recovery**, and **3×3 micro-shift refinement** on marginal hypotheses.

---

## Results

All comparisons below evaluate the shipped **`models/v5`** decoder (`libft8nn` / `bench/run_real.py` defaults; lighter `models/v4` `0.84M` remains available in the repo) against four external decoders on identical 12 kHz mono WAV recordings:

- **`jt9` deep (`jt9 -8 -d 3`)** — WSJT-X 3.0.2 Improved at its deepest search setting;
- **`jtdx` (`JTDX 2.2.x` defaults)** — `ndepth=3`, `nft8cycles=1`, low sync thresholds, duplicate suppression on (`tools/jtdx_ft8_file.f90`);
- **`jtdx` deep (`JTDX -w -c 3 -s 2`)** — JTDX at its sensitivity ceiling (SWL 51-block mode, 9 subtraction passes, extra sub-pass; ~8–10× `ft8nn` CPU);
- **`ft8lib` (`kgoba/ft8_lib` `decode_ft8`)** — lightweight single-pass BP baseline (the reference implementation family used by mobile apps such as FT8CN/FT8TW).

### Sensitivity

Synthetic 15 s benchmark sets (`bench/make_set.py`: 10 signals per slot, 30 slots per 1 dB SNR step, real messages from `ft8nn/data/messages.json`; a decode counts only on exact text match with `|DT| ≤ 0.5 s`, anything else is a false decode). Thresholds are SNR in 2,500 Hz (WSJT-X convention) for 50% decode probability — **lower is better**:

| Channel (`bench/make_set.py`, `models/v5`) | `jt9 -8 -d 3` (50%) | `ft8nn` (50% / 90%) | Gain at 50% | False decodes |
|---|---:|---:|---:|---:|
| **AWGN** (`seed 1`, 300 slots) | −21.31 dB | **−22.58 dB** / −21.28 dB | **+1.27 dB** | 0 / 3,000 signals |
| **Moderate Watterson fading** (`0.5 Hz` Doppler / `1 ms` delay, `seed 2`, 390 slots) | −19.40 dB | **−20.46 dB** / −17.65 dB | **+1.06 dB** | 0 / 3,900 signals |
| **Disturbed Watterson fading** (`1.0 Hz` Doppler / `2 ms` delay, `seed 3`, 450 slots) | −19.19 dB | **−20.28 dB** / −18.14 dB | **+1.09 dB** | 0 / 4,500 signals |
| **Pure Gaussian noise** (`10,000` slots `noise10k` + `100` slots `noise`) | – | – | – | **0 false decodes** |

On HF's steep weak-signal density distribution, ~1.0–1.2 dB of threshold gain translates into **+22–28% more real off-air decodes** per 15 s period without raising the false-decode floor.

### Extra Decodes

#### Multi-receiver HF validation set (`datasets/ft8-validation-set`, `runs/r02` & `r05`–`r14`)

The off-air validation set comprises **7,172 slots** from **60 public KiwiSDR receivers** across all 10 HF FT8 bands (`160 m`–`10 m`), all 6 continents, and day/twilight/night propagation — strictly disjoint in receiver location (`0.1°` + URL) from the training recordings and from the earlier v1 validation runs (`excluded_sites.json`). Each band is recorded simultaneously on groups of 3–4 KiwiSDRs `50–1,500 km` apart alongside live OpenWebRX real-time FT8 decode streams and global PSK Reporter MQTT spots.

Each block in `sets/{small,third,full}.txt` decodes 2 unscored lead-in slots followed by 8 scored slots (2 min) as an independent sequence so stateful decoders (`ft8nn`, `JTDX`) have identical warm-up across set sizes. `collect/verify.py` classifies every checkable decode (unhashed transmitter callsign) into:

1. **`slot`** — transmitter spotted on PSK Reporter by a reporter **> 50 km** from our receiver in the exact 15 s slot (`±50 Hz` after per-receiver calibration);
2. **`xconf`** — identical message decoded without a-priori information in the same slot by another recorded KiwiSDR or live OpenWebRX stream **≥ 50 km** away (`±50 Hz`, `±0.5 s` of 6-min pair median DT);
3. **`confirmed` = `slot + xconf`** — independent same-slot external corroboration;
4. **`active`** / **`repeat`** — transmitter spotted on the band within `±10 min`, or decoded in `≥ 2` slots on the same receiver;
5. **`unconf`** — never spotted on the band during the session and heard only once (false-decode proxy);
6. **`xconf-strict` (`--others`)** — for decodes *exclusive* to a single decoder on that receiver, requires another SDR `≥ 50 km` away to have decoded the identical message within **4 Hz** and **0.2 s**.

**5-decoder head-to-head on `sets/third.txt` (`265` blocks, `2,650` decoded / `2,120` scored slots across all 11 runs `r02`, `r05`–`r14`; 8-core Apple M1, `6` workers):**

| Decoder | Decodes | vs `jt9` | Checkable | `slot` | `xconf` | **Confirmed (`slot+xconf`)** | vs `jt9` | Conf % | `active` | `unconf` | Core-s / slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ft8lib` (`decode_ft8`) | 29,780 | −44.2% | 29,175 | 22,029 | 6,527 | 28,556 | −43.6% | 97.9% | 618 | **0** | 0.02 s |
| `jt9` deep (`jt9 -8 -d 3`) | 53,322 | – | 52,301 | 39,445 | 11,228 | 50,673 | – | 96.9% | 1,577 | **44** | 3.66 s |
| `jtdx` (2.2.x defaults) | 56,642 | +6.2% | 56,120 | 41,862 | 12,168 | 54,030 | +6.6% | 96.3% | 2,081 | **5** | 4.39 s |
| `jtdx` deep (`-w -c 3 -s 2`) | 59,340 | +11.3% | 58,800 | 43,704 | 12,665 | 56,369 | +11.2% | 95.9% | 2,403 | **20** | 33.05 s |
| `ft8nn` (`models/v4`, C `3A`) | 65,919 | +23.6% | 64,783 | 48,169 | 13,649 | 61,818 | +22.0% | 95.4% | 2,951 | **6** | 4.04 s |
| **`ft8nn` (`models/v5`, C `3A`)** | **66,408** | **+24.5%** | **65,268** | **48,479** | **13,773** | **62,252** | **+22.9%** | **95.4%** | **3,004** | **4** | **8.96 s** |

- **Gain over WSJT-X `jt9 -8 -d 3`:** **`+13,086` extra decodes (`+24.5%`, `+6.17` extra decodes in every 15 s slot)** and **`+11,579` extra confirmed decodes (`+22.9%`)**, winning on **all 11 of 11 runs**.
- **Gain over JTDX:** **`+17.2%` decodes (`+9,766`) / `+15.2%` confirmed (`+8,222`)** over `jtdx` defaults, and **`+11.9%` decodes (`+7,068`) / `+10.4%` confirmed (`+5,883`)** over `jtdx` deep (`-w -c 3 -s 2`) at **`3.7×` lower CPU** (`66.0 min` vs `244.0 min` wall; `models/v4` runs at `8.2×` lower CPU).
- **Gain over `models/v4`:** **`+489` extra decodes (`+0.74%`) / `+434` extra confirmed (`+0.70%`)** — `1,033` `v5`-only decodes (`868` confirmed, `165` active, **`0` unconf**) while eliminating both of `v4`'s actual false decodes.
- **False-decode audit (`unconf`):** All **4** of `models/v5`'s `unconf` rows in `66,408` decodes are **genuine unspotted or free-text on-air signals** (`CQ D01GMW JO31` and `CQ DX IN80CE`, both decoded via plain BP by all four deep decoders; `<UA1AAP> R8QBH/1`, an active QSO partner also decoded by `jt9` and `jtdx_deep`; and `DL1NB JO30`, a free-text grid message from active station `DL1NB` where `verify.py` parsed `JO30` as the sender), leaving **0 actual false decodes in 66,408 (`0.000%`)** — vs **17** random false decodes in `jtdx` deep (including 4 `DE <call> TU` + contest-exchange double hallucinations) and **41** in `jt9`.

**Strict exclusive confirmation on `sets/third.txt` (`verify.py --others`, 4 Hz / 0.2 s on another SDR ≥ 50 km away):**

| Decoder | Exclusive decodes | `xconf-strict` | Strict % | `unconfirmable` | `unconfirmable` base tiers |
|---|---:|---:|---:|---:|---|
| `ft8lib` | 5 | 3 | 60.0% | 2 | `slot`: 1, `active`: 1 |
| `jtdx` | 96 | 45 | 46.9% | 51 | `slot`: 26, `active`: 24, `unconf`: 1 |
| `jt9` deep | 167 | 88 | 52.7% | 79 | `slot`: 27, `active`: 11, `unconf`: 41 |
| `jtdx` deep | 516 | 186 | 36.0% | 330 | `slot`: 173, `xconf`: 1, `active`: 140, `unconf`: 16 |
| **`ft8nn` (`models/v5`)** | **7,575** | **4,876** | **64.4%** | **2,699** | **`slot`: 1,765, `xconf`: 8, `active`: 925, `unconf`: 1** |

`ft8nn` recovers **7,575 decodes that none of `{jt9, ft8lib, jtdx, jtdx_deep}` found on the same receiver**; **64.4% (`4,876`)** are independently verified within `4 Hz` and `0.2 s` on another SDR `≥ 50 km` away, and `99.96%` of the remainder (`2,698 / 2,699`, mostly on single-Kiwi continents or weaker than the partner SDRs' `jt9` confirmers) are PSK Reporter `slot` or `active` (the lone `unconf` is `DL1NB JO30`, a genuine free-text grid message from active station `DL1NB`).

**Pairwise callsign-slot overlap on `sets/third.txt` (`(run, station, slot, sender)` pairs):**

| Comparison (`A` vs `B`) | Decoded by both | `A`-only (`confirmed` / `active` / `unconf`) | `B`-only (`confirmed` / `active` / `unconf`) |
|---|---:|---|---|
| `jt9` vs `ft8nn` (`nn_v5`) | 51,410 | 775 (`697` / `36` / `41`) | **13,699 (`12,230` / `1,466` / `1`)** |
| `jtdx` vs `ft8nn` (`nn_v5`) | 54,261 | 1,679 (`1,472` / `204` / `2`) | **10,848 (`9,654` / `1,188` / `2`)** |
| `jtdx` deep vs `ft8nn` (`nn_v5`) | 56,425 | 2,139 (`1,818` / `307` / `13`) | **8,684 (`7,692` / `990` / `1`)** |
| `ft8nn` (`nn_v4`) vs `ft8nn` (`nn_v5`) | 64,076 | 551 (`463` / `86` / `2`) | **1,033 (`868` / `165` / `0`)** |

**Quick-check `sets/small.txt` (`16` blocks, `128` scored slots across all 10 bands & 6 continents):** ranks all decoders identically — `ft8lib` `1,545` (`−44.6%`, `0` `unconf`), `jt9` `2,789` (`2` `unconf`), `jtdx` `2,970` (`+6.5%`, `0` `unconf`), `jtdx` deep `3,128` (`+12.2%`, `2` `unconf`), `ft8nn` `v4` `3,396` (`0` `unconf`), and **`ft8nn` `v5` `3,420` (`+22.6%` vs `jt9`, `+15.2%` vs `jtdx`, `+9.3%` vs `jtdx` deep, `0` `unconf`, `7.56 s/slot/core` `3A` / `7.22 s` `3B`)**.

#### Archived v1 unseen validation runs (`val2`–`val4`, full 30-minute continuous streams)

On the earlier v1 full-receiver validation runs (`120` consecutive slots per receiver, PSK Reporter `slot` confirmation without `xconf`; see `docs/decoder-comparison.md` and `STATUS.md`):

- **Unseen runs 2 + 3 (`21` fresh KiwiSDRs, `2,524` slots, `models/v4`):** **`61,169` decodes / `45,313` slot-confirmed / `2` unconf** (1 real unspotted DX `K1BMW UA0LAQ -17` spotted 13 min later, 1 actual false) vs `jt9 -d 3`'s **`47,815 / 35,881 / 33`** (**`+27.9%` decodes / `+26.3%` slot-confirmed**), `JTDX` defaults' **`51,572 / 38,560 / 4`** (**`+18.6%` / `+17.5%`**), and `JTDX` deep's **`53,738 / 40,057 / 25`** (**`+13.8%` / `+13.1%`**).
- **Repeat & Chase stage integrity:** across wrong-band shuffle nulls (`223,643` repeat tests and `106,000` cross-band Chase pairs), false acceptances are **0**, and on unseen Run 2 every one of the `205` `rp` decodes whose sender `jt9` also decoded matches `jt9` **205 / 205 (`100%`)** in exact message text (`0` stale repeats).

---

## Performance & Resource Footprint

`libft8nn` (`c/`) is plain C11, linking `onnxruntime` on all platforms plus Apple `-framework Accelerate` on macOS (where `c/src/nn_accel.c` executes `SoftDemod` natively without opening an `OrtSession`, keeping `onnxruntime` as an automatic fallback):

| Platform / Backend (`models/v5`, `2.62M` params) | Busy 40 m (`~55` dec/slot), 1 thread | Busy 40 m, 4 P-cores (`--threads 0`) | Live 11.8 s early pass (`--early 141696`, 4T) | Peak RSS (4T) |
|---|---:|---:|---:|---:|
| **macOS arm64 default** (`c/src/nn_accel.c`: `Accelerate` AMX + NEON, parses `ft8nn.onnx` directly) | **6.67 s/slot** (max 6.96 s) | **3.43 s/slot** (max 3.58 s) | **1.86 s** (max 1.89 s; budget 2.60 s) | **186 MiB** |
| **Linux / Windows default** (`FT8NN_BACKEND=ort`: ONNX Runtime 1.31.1 + `230 KB` `screener.onnx`) | **10.45 s/slot** | **3.50 s/slot** | **1.12 s** (max 1.24 s; budget 2.60 s) | **369 MiB** (212 MiB 1T) |

*(Measured on an idle 8-core Apple M1, `caffeinate -dims`, 0 sleep events; Mac mini M4 is ~1.8× faster. Decoding is deterministic across thread counts; in streaming mode, the strongest pass-0 signals are emitted ~0.2–0.3 s after a request begins. The lighter `models/v4` (`0.84M`, `1.61 s` 4T / `0.80 s` early on M1) remains in the repo for lower-power hardware.)*

- **Option 3A (macOS):** `c/src/nn_accel.c` loads float32 weights straight from `models/v5/ft8nn.onnx` (`10.49 MB`) and executes `SoftDemod` in thread-local scratch via `cblas_sgemm` + ARM NEON (**zero decode changes** vs ONNX Runtime), falling back to ONNX Runtime automatically for custom graphs or `FT8NN_BACKEND=ort`.
- **Option 3B (Linux / Windows):** pairs `ft8nn.onnx` with `models/v5/screener.onnx` (`53k` params, `230 KB` 1-layer `Screener` trained to predict `v5` expected bit errors), screening main-pass candidate hypotheses at `exp_err < 69.0` while running targeted `cochannel`, `refine`, and `repeat` stages unscreened (`100.00%` parity on `sets/small.txt` and busy `01_40m`, `0` noise false decodes).
- **ONNX Runtime privacy:** `ft8nn_open()` sets `ORT_DISABLE_TELEMETRY=1` and calls `DisableTelemetryEvents` before session creation.

---

## Quick Start

### 1. Build the C library & CLI (`c/`)

Supported in CI on **macOS arm64**, **Ubuntu 24.04 x64 & arm64** (`.github/workflows/linux.yml`), and **Windows x64** via MSYS2 MinGW-w64 UCRT64 (`.github/workflows/windows.yml`).

```sh
./tools/get_onnxruntime.sh      # downloads pinned official ONNX Runtime 1.31.1 into third_party/ (once)
make -C c                       # builds c/build/libft8nn.{a,dylib|so} (ft8nn.dll on Windows) and c/build/ft8nn_cli

# Decode 15 s 12 kHz mono WAV slots (chronological order enables cross-slot context, Chase & hash resolution):
c/build/ft8nn_cli --threads 0 --time models/v5/ft8nn.onnx slot1.wav slot2.wav
```

Key C API entry points (`c/include/ft8nn.h`):
- `ft8nn_open(onnx_path, n_threads)` / `ft8nn_close(ctx)` — `n_threads = 0` uses one worker per performance core;
- `ft8nn_decode_at(ctx, audio12k, n, slot_time, out, max_out)` — full-slot decode with cross-slot context, Chase, and callsign hash learning;
- `ft8nn_decode_stream(...)` — streams finalized decode batches via callback during each pass;
- `ft8nn_decode_early(...)` + `ft8nn_decode_final(...)` — two-stage live decoding at `11.8 s` and `14.4 s`;
- `ft8nn_set_range(ctx, nfa, nfb)` — clamps search range to `100..4910 Hz` matching `jt9`.

### 2. Use inside WSJT-X (`wsjtx/ft8nn_sidecar`)

`ft8nn_sidecar` implements the external FT8 decoder pipe protocol (`WSJTX_FT8_DECODER`, documented in [`wsjtx/README.md`](wsjtx/README.md)): WSJT-X streams period metadata as JSON + 12 kHz PCM over stdin and receives streaming FT8 decodes over stdout, falling back cleanly to `jt9` if the sidecar exits or no model is found.

```sh
make -C c && make -C wsjtx
make -C wsjtx test              # runs 8 protocol, range, early/final sequence, and fallback checks

WSJTX_FT8_DECODER="$PWD/wsjtx/build/ft8nn_sidecar --model $PWD/models/v5/ft8nn.onnx" \
  /Applications/wsjtx.app/Contents/MacOS/wsjtx
```

### 3. Live off-air side-by-side comparison (`tools/live_compare.py`)

Streams live 12 kHz audio (`pcm-zstd` lossless when supported, Opus fallback) and remote FT8 decodes from public UberSDR instances with the skimmer add-on, private `--instance HOST:PORT` receivers, or live OpenWebRX servers, displaying local `libft8nn` decodes, remote decodes, and live TLS PSK Reporter MQTT spots (`mqtt.pskreporter.info:1884`) in aligned curses columns:

```sh
make -C c
python3 tools/live_compare.py                             # interactive picker (fair skimmer/OpenWebRX sources)
python3 tools/live_compare.py --instance 192.168.1.20:8080  # compare against a specific UberSDR instance
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `models/v5/` | Shipped model (`d=192, L=6, h=6, ff=576`, `2.62M` params): `model.pt` (PyTorch), `ft8nn.onnx` (`10.49 MB`), `screener.{pt,onnx}` (`230 KB` ORT pre-screener), `log.json` (`models/v4/` kept as baseline/fast fallback) |
| `c/` | `libft8nn` portable C11 decoder (`src/nn_accel.c`, `decode.c`, `frontend.c`, `ldpc.c`, `subtract.c`, `fft.c`, `par.c`) and `ft8nn_cli` |
| `wsjtx/` | `ft8nn_sidecar` external FT8 decoder for WSJT-X + `fake_wsjtx` protocol test harness (`wsjtx/README.md`) |
| `ft8nn/` | Python reference decoder (`ft8.py`, `frontend.py`, `model.py`, `nn_metric.py`, `ldpc.py`, `decoder.py`, `subtract.py`, `message.py`) and synthetic baseband generator (`synth_bb.py`, `channel.py`) |
| `train.py` | Synthetic + real-noise-bank PyTorch training loop (`--cfg v1..v5`) |
| `bench/` | Synthetic benchmark generator (`make_set.py`), `jt9` & `ft8nn` runners (`run_jt9.py`, `run_ours.py`, `run_real.py`), SNR threshold reporter (`report.py`) |
| `collect/` | KiwiSDR recorder, PSK Reporter MQTT capture, `verify.py` ground-truth scorer, SHA-256 manifest tools, and archived run metadata (`docs/data-collection.md`) |
| `tools/` | Validation set block runner (`run_set.py`), multi-decoder comparison (`compare_decoders.py`), ONNX exporter (`export_onnx.py`), screener trainer (`train_screener.py`), C==Python golden verifier (`golden_c.py`), JTDX & `ft8_lib` build/run drivers, and live comparison UI (`live_compare.py`) |
| `datasets/` | Read-only Git LFS submodules (`ft8-training-data`, `ft8-validation-set`; packed FLAC + `.jsonl.xz`) |

---

## Reproducing Benchmarks & Training

### Python environment & unit tests

Requires Python ≥ 3.12 with [`uv`](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pytest -q
uv run python tools/ci_smoke.py                           # C == Python check on synthetic slots (no LFS data needed)
```

### Synthetic sensitivity & noise benchmarks

```sh
uv run python bench/make_set.py --out data/bench/awgn      --channel awgn      --snrs=-25:-16 --files 30 --seed 1
uv run python bench/make_set.py --out data/bench/moderate  --channel moderate  --snrs=-24:-12 --files 30 --seed 2
uv run python bench/make_set.py --out data/bench/disturbed --channel disturbed --snrs=-24:-10 --files 30 --seed 3
uv run python bench/make_set.py --out data/bench/noise     --channel awgn      --snrs=-80:-80 --files 100 --seed 9
uv run python bench/make_set.py --out data/bench/noise10k  --channel awgn      --snrs=-80:-80 --files 10000 --seed 19

uv run python bench/run_ours.py data/bench/awgn --tag nn_v5 --model models/v5/model.pt --also-classical
uv run python bench/report.py data/bench/awgn --dt-max 0.5
```

### Off-air validation set & 5-decoder comparison

Fetch and unpack the validation recordings (`docs/data-collection.md`), then run and score any block set (`small`, `third`, or `full`):

```sh
git submodule update --init
(cd datasets/ft8-validation-set && python3 tools/datarepo.py unpack runs \
  --manifest runs/r02/MANIFEST.sha256 --manifest runs/r05/MANIFEST.sha256 --manifest runs/r06/MANIFEST.sha256 \
  --manifest runs/r07/MANIFEST.sha256 --manifest runs/r08/MANIFEST.sha256 --manifest runs/r09/MANIFEST.sha256 \
  --manifest runs/r10/MANIFEST.sha256 --manifest runs/r11/MANIFEST.sha256 --manifest runs/r12/MANIFEST.sha256 \
  --manifest runs/r13/MANIFEST.sha256 --manifest runs/r14/MANIFEST.sha256)

# Optional external baselines (requires gfortran, cmake, pkg-config, fftw, boost for JTDX):
python3 tools/jtdx_build.py
sh tools/ft8lib_build.sh

# Decode & score a validation block set (small = 16 blocks, third = 265 blocks, full = 807 blocks):
for dec in ft8lib jt9 jtdx jtdx_deep; do
  python3 tools/run_set.py --set third --decoder "$dec" --tag "$dec" --workers 6
done
python3 tools/run_set.py --set third --decoder ft8nn --tag nn_v5 --workers 6

POOL="jt9,nn_v5,jtdx,jtdx_deep,ft8lib"
python3 tools/run_set.py --set third --verify-only --tag nn_v5 --others jt9,ft8lib,jtdx,jtdx_deep --pool-tags "$POOL" --list
python3 tools/compare_decoders.py --set third --tags jt9 ft8lib jtdx jtdx_deep nn_v5
```

### Retraining `models/v5` & exporting ONNX

```sh
# 1. Build residual real-noise bank from training recordings only:
uv run python tools/make_noise_bank.py datasets/ft8-training-data/recordings data/real nn_v3_opt8 data/noise/train_bank_v4.npy

# 2. Stage 1 weak-signal pretraining (--cfg v1) + Stage 2 v5_cfg (passband tilt/rolloff, AGC pumping, wider multipath, real noise):
uv run python train.py --cfg v1 --d 192 --layers 6 --heads 6 --ff 576 --lr 8e-4 --steps 8000 --seed 1 --out runs/v5_d192_l6_s1
uv run python train.py --cfg v5 --init runs/v5_d192_l6_s1/model.pt --d 192 --layers 6 --heads 6 --ff 576 --lr 4e-4 --steps 10000 \
  --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1 --out runs/v5_cfg
uv run python tools/train_screener.py --teacher runs/v5_cfg/model.pt --cfg v5 --noise-bank data/noise/train_bank_v4.npy --out runs/v5_cfg/screener.pt
uv run python tools/export_onnx.py runs/v5_cfg/model.pt runs/v5_cfg/ft8nn.onnx
```

Detailed development history, ablation numbers, and per-stage validations are recorded in [`STATUS.md`](STATUS.md) and [`docs/decoder-comparison.md`](docs/decoder-comparison.md).
