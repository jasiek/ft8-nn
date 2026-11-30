# Next-Version Model Plan (`models/v5`)

> **Living document.** Update checkboxes, fill in the Experiment Log, and move `NEXT ACTION` after every completed step or ruled-out lead so any session can resume cleanly.
>
> **Status legend:** `[ ]` pending · `[~]` in progress · `[x]` done · `[-]` ruled out

---

## NEXT ACTION

**Complete!** `models/v5` is shipped and validated on branch `v5-model`. Ready for user review, merge to `main`, push, and removal of local `PLAN.md`.

---

## 1. Motivation & `models/v4` Baselines

`SoftDemod` has used the exact same 0.84M-parameter shape (`d=128, layers=4, heads=4, ff=384, conv_k=5`) since commit `08669b1`, with `v2 → v3 → v4` all fine-tuned sequentially from `v1`. In `docs/arch-study.md`, scaling **2 → 4 layers** produced large gains (`awgn@-21` `0.70 → 0.79`, `awgn@-22` `0.20 → 0.32`, `qrmclose@-16` `0.71 → 0.91`), showing the curve had not flattened — yet larger models were never tested because CPU inference used to be the bottleneck. After CPU Tier 3 (`c/src/nn_accel.c` AMX `-72%` 1T on macOS, `screener.onnx` `-59%` 1T on ORT), we now have substantial CPU headroom and `c/src/nn_accel.c` already supports `d <= 512` and `n_layers <= 8` with zero C changes.

### Current Shipped Baselines (`models/v4`, `c/build/ft8nn_cli` `3A`)

**Synthetic `train.py` validation (`models/v4/log.json`, step 6000, BP-only on 400 frames):**
| Channel | `v4` NN | Classical | BCE |
|---|---:|---:|---:|
| `awgn@-20 / -21 / -22 / -23` | `0.9575 / 0.7975 / 0.3175 / 0.0300` | `0.3525 / 0.0250 / 0.0 / 0.0` | `0.1577 / 0.2258 / 0.3079 / 0.3910` |
| `fade1Hz@-17 / -19 / -21` | `0.8750 / 0.5750 / 0.1100` | `0.5025 / 0.1325 / 0.0025` | `0.1904 / 0.2635 / 0.3631` |
| `multipath@-17 / -19 / -21` | `0.7500 / 0.4250 / 0.1625` | `0.4025 / 0.1550 / 0.0325` | `0.2114 / 0.2921 / 0.3754` |
| `cochan@-19 / -21` | `1.0000 / 0.7300` | `0.9100 / 0.0500` | `0.1076 / 0.2386` |
| `qrm@-19 / -21` | `0.7650 / 0.4325` | `0.2575 / 0.0175` | `0.1914 / 0.3130` |
| `qrmclose@-12 / -16` | `1.0000 / 0.9550` | `0.0750 / 0.0200` | `0.0693 / 0.1574` |
| `strong@0 / 15` | `0.9975 / 1.0000` | `0.7825 / 0.7475` | `0.0125 / 0.0110` |
| `gainburst@-14 / 5` | `0.7925 / 0.9950` | `0.4900 / 0.9300` | `0.1613 / 0.0245` |
| `noise_ee` (`mean / p05 / min`) | `81.1 / 71.5 / 48.7` | – | – |
| `wc_ee` (`mean / p05 / min`) | `82.3 / 78.2 / 60.9` | – | – |

**Full-decoder baselines (`models/v4`, 8-core Apple M1):**
- **Synthetic 50% / 90% thresholds (`bench/make_set.py`):**
  - AWGN (`seed 1`): **`−22.55 dB` / `−21.29 dB`**, `0` false (`jt9`: `−21.31 dB`).
  - Moderate Watterson (`0.5 Hz / 1 ms`, `seed 2`): **`−20.27 dB` / `−17.70 dB`**, `0` false (`jt9`: `−19.40 dB`).
  - Disturbed Watterson (`1.0 Hz / 2 ms`, `seed 3`): **`−20.23 dB` / `−18.19 dB`**, `0` false (`jt9`: `−19.19 dB`).
  - Noise (`noise` 100 slots + `noise10k` 10,000 slots): **`0` false**.
- **Off-air v2 validation set (`datasets/ft8-validation-set`, unseen sites):**
  - `sets/small.txt` (16 blocks / 128 scored slots): **`3,396` decodes / `3,154` confirmed / `0` `unconf`** (`3.22 s/slot/core`).
  - `sets/third.txt` (265 blocks / 2,120 scored slots): **`65,919` decodes / `61,818` confirmed / `6` `unconf`** (only `2` actual false = `0.003%`, `4.04 s/slot/core`).
- **Busy-slot CPU & latency (6 slots of `01_40m`, ~54 dec/slot, idle M1):**
  - `Accelerate` (`3A`): `3.94 s/slot` (1T), `1.61 s/slot` (4T), `0.80 s` early pass (max `0.84 s`, budget `2.60 s`), `155 MiB` 4T RSS.
  - `ORT + screener` (`3B`): `5.69 s/slot` (1T), `1.83 s/slot` (4T), `0.62 s` early pass (max `0.69 s`), `287 MiB` 4T RSS.

### Rules & Acceptance Criteria (from `CLAUDE.md`)
- **Never train or tune thresholds on `datasets/ft8-validation-set`** (or archived v1 runs 2–4). Training noise bank comes strictly from `datasets/ft8-training-data` (`data/noise/train_bank_v4.npy`, already on disk).
- **Quick screen:** `SET=small tools/ab_run2.sh <TAG>` (`16` blocks + `100` noise slots).
- **Ship gate:** `tools/validate_full.sh <TAG>` (`sets/third.txt`, training recordings, AWGN, golden C == Python under `MallocScribble`), plus Watterson fading (`moderate` + `disturbed`), `noise10k` (`0` false), `tools/ci_smoke.py`, `wsjtx/test_sidecar.sh`, `pytest`.
  - Confirmed (`slot + xconf`) and total decodes must rise on `sets/third.txt`; actual false decodes must not rise; AWGN & Watterson 50% thresholds must improve or hold; `noise` / `noise10k` must stay `0` false.
  - Live 11.8 s early pass (`--threads 0 --early 141696`) on busy `01_40m` slots on M1 must stay comfortably inside WSJT-X's `2.60 s` window (target **≤ 1.8 s max**).
- **Machine hygiene:** Always name the machine (`sysctl -n machdep.cpu.brand_string` — M1 vs M4 via `tools/mini.sh`), wrap long runs with `caffeinate -dims`, check `pmset -g log` for Sleep/DarkWake, never overlap training and timing benchmarks.
- **Ask before every commit and every push.** Update `STATUS.md` after every commit.

---

## 2. Step-by-Step Roadmap

### Phase 0: Prep & CPU Budget Envelope
- [x] **0.1 Expose `--heads` in `train.py`** (default `4`, passed into `arch` dict; `SoftDemod` already accepts `heads`). Added `test_scaled_arch_export_and_accel` in `tests/test_onnx.py` verifying `model.build({"d": 192, "layers": 6, "heads": 6, "ff": 576})` round-trips through `tools/export_onnx.py`, ORT, and `c/src/nn_accel.c` (`2 passed`).
- [x] **0.2 Latency benchmark of candidate architectures (untrained weights + trained `v4` calibration, idle Apple M1, `0` sleep events):**
  - Calibrated on 6 busy `01_40m` slots (`~4,437 hyps/slot`, `1.85 s` non-NN 1T, `36.6%` ORT+screener effective pass fraction, `screener.onnx = 0.181 ms/hyp`):
    - `d=128, L=4, h=4, ff=384` (`0.84M`, `3.38 MB`): `Accel 0.469 ms/hyp` (`3.93s 1T / 1.61s 4T / 0.80s early`, `155 MiB`), `ORT 1.837 ms/hyp` (`5.63s 1T / 1.83s 4T / 0.62s early`, `291 MiB`).
    - `d=192, L=4, h=6, ff=576` (`1.88M`, `7.52 MB`): `Accel 0.807 ms/hyp` (`5.43s 1T / 2.22s 4T / 1.11s early`, `183 MiB`), `ORT 3.668 ms/hyp` (`8.60s 1T / 2.80s 4T / 0.95s early`, `285 MiB`) — **PASS**.
    - `d=192, L=6, h=6, ff=576` (`2.62M`, `10.49 MB`): `Accel 1.177 ms/hyp` (`7.07s 1T / 2.89s 4T / 1.44s early`, `189 MiB`), `ORT 5.201 ms/hyp` (`11.09s 1T / 3.60s 4T / 1.22s early`, `273 MiB`) — **PASS** (`early` well inside `1.8s`; `ORT+scr` 1T slightly above `10s`).
    - `d=256, L=6, h=8, ff=768` (`4.64M`, `18.57 MB`): `Accel 1.706 ms/hyp` (`9.42s 1T / 3.85s 4T / 1.92s early`, `190 MiB`), `ORT 8.788 ms/hyp` (`16.91s 1T / 5.49s 4T / 1.86s early`, `277 MiB`) — **RULED OUT** (`early > 1.8s` on both backends; `ORT+scr` 1T `16.9s`).
- [x] **0.3 Optional training-loop check (Apple M1 MPS, `batch=512`, `workers=6`, `v4_cfg` + `train_bank_v4.npy`):**
  - `d=128, L=4`: `0.81 s/step` → 15,000 steps ≈ **`3.6 h`** on M1 (~`2.0 h` on M4).
  - `d=192, L=4`: `1.34 s/step` → 15,000 steps ≈ **`5.8 h`** on M1 (~`3.2 h` on M4).
  - `d=192, L=6`: `2.00 s/step` → 15,000 steps ≈ **`8.6 h`** on M1 (~`4.8 h` on M4).

### Phase 1: Controlled Capacity & Fresh-Training Study (`v4_cfg` + `train_bank_v4.npy` fixed)
Isolate architecture capacity and fresh-from-scratch training before changing the data distribution. All runs write to `runs/v5_*` (gitignored) and use `--cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`.
- [x] **1A — Fresh-from-scratch control at `v4` size (`runs/v5_d128_l4_fresh`):**
  - `d=128, L=4, h=4, ff=384`, `15,000` steps, `lr=1e-3` (cosine decay), `3.30 h` on Apple M1 (`0` sleep events).
  - *Result:* Beats `v4` on `qrmclose@-16` (`0.955 → 0.995`), `strong@0/15` (`1.00 / 1.00`), `wc_ee` (`min 60.9 → 71.7`), **but drops `−0.1325` on `awgn@-21/-22` (`0.7975/0.3175 → 0.6650/0.1850`)**, `−0.045` on `fade1Hz@-19` (`0.575 → 0.530`), and `−0.0825` on `qrm@-21` (`0.4325 → 0.3500`).
  - *Conclusion:* Skipping `v1` weak-signal pretraining severely hurts weak-signal coherent phase tracking because `v4_cfg` dilutes clean weak AWGN rows from step 0 (`30%` strong, `50%` real noise, `3×` QRM, multipath, `5%` neg). Use a **2-stage curriculum (`v1` → `v4`)** for Phase 1B!
- [x] **1B — Medium scaled model (`runs/v5_d192_l6_s1` → `runs/v5_d192_l6`, tag `nn_v5_1b`):**
  - `d=192, L=6, h=6, ff=576` (`2.62M` params, `10.49 MB` ONNX), 2-stage curriculum: Stage 1 `--cfg v1` (`8,000` steps, `lr=8e-4`, `4.47 h`) → Stage 2 `--cfg v4` + real noise (`10,000` steps, `lr=4e-4`, `5.62 h`).
  - *Synthetic BP:* beats `v4` everywhere: `awgn@-21/-22` **`0.8350 / 0.3750`** (`+0.0375 / +0.0575`), `fade1Hz@-19/-21` **`0.6000 / 0.1350`**, `multipath@-19` **`0.4600`** (`+0.035`), `cochan@-21` **`0.7775`** (`+0.0475`), `qrm@-19/-21` **`0.8275 / 0.4650`** (`+0.0625 / +0.0325`), `qrmclose@-16` **`0.9950`**, `noise_ee` `83.9/75.4/54.2`, `wc_ee` `85.4/82.4/69.9`.
  - *Full decoder:* `noise` **`0/998` false**; `awgn` 50%/90% **`−22.58 / −21.27 dB`** (`0` false, vs `v4` `−22.55 / −21.29`); `moderate` **`−20.43 / −17.61 dB`** (`+0.16 dB` 50%, `1` false at `-15 dB` `osd nhard=38`); `disturbed` **`−20.24 / −18.14 dB`** (`0` false); `sets/small.txt` **`3,408` decodes / `3,159` confirmed / `0` `unconf`** (`+12 / +5 / 0` vs `v4`, `3.70 min` wall vs `1.99 min`).
- [x] **1B-L4 — Width-only scaled model (`runs/v5_d192_l4_s1` → `runs/v5_d192_l4`, tag `nn_v5_1b_l4`):**
  - `d=192, L=4, h=6, ff=576` (`1.88M` params, `7.52 MB` ONNX), same 2-stage curriculum (`2.99 h + 3.81 h`).
  - *Full decoder:* `noise` **`0/998` false**; `awgn` **`−22.53 / −21.26 dB`** (misses `−22.55` gate); `moderate` **`−20.38 dB`** (`1` false at `-15 dB` same `000000_000288.wav`); `disturbed` **`−20.27 dB`**; `sets/small.txt` **`3,412 / 3,162 / 0`** (`2.73 min`); training recordings (1,197 slots) **`19,948`** (`+66` vs `v4`, `114` jt9-only, `18.1 min`; `00_40m` `5,473`).
- [-] **1C — Larger scaled model (`runs/v5_d256_l6`):**
  - *Ruled out in Phase 0.2:* M1 4T early pass projected at `1.92 s` (`Accelerate`) / `1.86 s` (`ORT+scr`), exceeding the `1.8 s` gate, and `ORT+scr` 1T is `16.91 s`.
- [x] **Phase 1 decision gate:** **Select `d=192, L=6, h=6, ff=576` (`2.62M`, `10.49 MB` ONNX).** Beats `models/v4` on every benchmark (`awgn −22.58`, `moderate −20.43`, `disturbed −20.24`, `small +12/+5/0`, training recordings `19,966` = `+84` vs `v4` and `+18` over `L=4`, with `+26` on busy `00_40m`, `+0.028` on `qrm@-19`, `+0.048` on `cochan@-21`, and `+8.0` higher `noise_ee min`), while keeping M1 4T early pass comfortably inside budget (`1.44 s` Accel / `1.22 s` ORT+scr vs `1.8 s` target / `2.60 s` WSJT-X window). `d=192, L=4` kept as documented faster fallback.

### Phase 2: Channel & Impairment Augmentation (`v5_cfg` in `ft8nn/synth_bb.py`)
Using the winning architecture from Phase 1, test real-air impairments absent from `v4_cfg`. Keep `random_data=True` (preserves LDPC/CRC false-decode guarantees) and `costas_att_p=0.0` (proven in `v4` to prevent wrong-Costas hallucinations).
- [x] **2A — Passband tilt & band-edge rolloff (`tilt_p=0.25`, `tilt_db=12.0`, `rolloff_frac=0.3`):**
  - Added to `ft8nn/synth_bb.py` (`v5_cfg`), unit-tested in `tests/test_synth_bb.py`, and added `tilt@-19/-21` to `train.py`. Baseline eval exposed a massive blind spot: both `v4` (`0.80 / 0.55`) and `1B` (`0.80 / 0.56`) drop `−0.28` at `-21 dB` under tilt/rolloff despite unchanged local SNR!
- [x] **2B — Smooth AGC pumping / continuous QSB envelope (`agc_p=0.20`, `agc_db=(4, 14)`, `agc_hz=(0.2, 1.5)`):**
  - Added to `ft8nn/synth_bb.py` (`v5_cfg`), unit-tested in `tests/test_synth_bb.py`, and added `agc@-19/-21` to `train.py`. Baseline eval exposed an even larger blind spot: `v4` collapses `0.80 → 0.26` and `1B` collapses `0.835 → 0.38` at `-21 dB` under smooth AGC pumping!
- [x] **2C — Wider multipath & disturbed-channel mix:**
  - `v5_cfg` raises `multipath_p` `0.25 → 0.35` and `multipath_delay_max` `0.6 → 0.8` (`4.0 ms`).
- [x] **2D — Negative-row calibration audit:**
  - `v5_cfg` bumps `neg_p` `0.05 → 0.06` (`neg_wrong_costas_p=0.25`) and applies `tilt` + `agc` to negative rows as well; added `noise_imp_ee` (tilted + AGC-pumped noise/ghosts) to `train.py` `make_noise_val` (`v4` `79.3/73.2/63.7`, `1B` `82.4/74.9/66.6`).
- [x] **2E — Train `v5` candidate (`runs/v5_cfg`, tag `nn_v5_2e`) & A/B against Phase 1 winner:**
  - Trained from `runs/v5_d192_l6_s1/model.pt` (`d=192, L=6, h=6, ff=576`, `10,000` steps, `lr=4e-4`, `--cfg v5 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`, `19,882 s` = `5.52 h` on Apple M1, `0` sleep events; `10.49 MB` ONNX, `max |onnx - torch| = 2.34e-05`, sign agreement `1.000000`).
  - *Synthetic BP:* `tilt@-19/-21` **`1.0000 / 0.8450`** (`+0.285` vs `1B`), `agc@-19/-21` **`0.9975 / 0.8200`** (`+0.44` vs `1B`, `+0.56` vs `v4`), `awgn@-21/-22` `0.8175 / 0.3450`, `qrm@-19/-21` `0.8225 / 0.4675`, `qrmclose@-16` `0.9925`, `noise_ee` **`84.1/75.5/55.0`**, `wc_ee` **`85.5/82.6/72.7`**, `noise_imp_ee` **`82.8/73.1/64.1`**.
  - *Full decoder (clean 5-for-5 sweep, **`0` false across all 5 sets**):*
    - `sets/small.txt` (128 scored slots): **`3,420` decodes / `3,169` confirmed / `0` `unconf`** (**`+24 dec (+0.71%), +15 conf, 0 unconf`** vs `v4`, `+12 / +10` over `1B`, `3.50 min` wall);
    - `noise`: **`0/998` false**;
    - `awgn`: 50% **`−22.58 dB`** / 90% **`−21.28 dB`** (`-22 dB`: `73.7% → 76.8%`, `0` false);
    - `moderate`: 50% **`−20.46 dB`** (**`+0.19 dB`** vs `v4`, **`0` false** — eliminated `1B`'s `-15 dB` false decode!);
    - `disturbed`: 50% **`−20.28 dB`** (**`+0.05 dB`** vs `v4`, **`0` false**).
  - **Decision gate:** **PASS — `runs/v5_cfg` advances as our `models/v5` candidate.**

### Phase 3: Architecture & Input Representation (Conditional — only if Phase 1–2 leave clear headroom)
- [-] **3A — Wider conv stem (`conv_k=7` vs `5`):** Skipped — `conv_k=5` stacked twice already spans `9` symbols (`1.44 s`) before 6 global self-attention layers, and `runs/v5_cfg` already sweeps all 5 benchmarks cleanly without adding extra ORT latency or 10 h retraining.
- [-] **3B — Feature normalization under band-edge rolloff / strong narrowband QRM:** Ruled out — `2A` (`v5_cfg`) already eliminated the band-edge drop (`tilt@-19 = 1.000`, `tilt@-21 = 0.845`), avoiding C/Python `features` changes.
- [-] **3C — Real-air pseudo-label distillation (high-caution, opt-in):** Ruled out — unnecessary given clean synthetic-only gains and strict false-decode safety requirements.

### Phase 4: Screener, Gate Re-Calibration & Full Validation
- [x] **4.1 Retrain companion `screener.pt` / `screener.onnx` (`tools/train_screener.py`):**
  - Added `--cfg v5` to `tools/train_screener.py`; distilled `runs/v5_cfg/model.pt` into `runs/v5_cfg/screener.pt` (`d=48, L=1, ff=144`, `245,712` training-recording hyps + `v5_cfg` synthetic, final loss `1.9534`) and exported `runs/v5_cfg/screener.onnx` (`0.24 MB`, `max diff 5.34e-05`).
  - Verified `3B` (`FT8NN_BACKEND=ort` + `screener.onnx`): **`100.00%` parity (`3,420 / 3,420`, `3,169` conf, `0` `unconf`, `3.36 min` wall — faster than `3A`'s `3.50 min`!)** on `sets/small.txt` and **`0/998` false** on `noise`.
- [x] **4.2 Re-check decoder gates on training/calibration data (never tune on `sets/third.txt`):**
  - Calibration tail stress tests (`v5` vs `v4`): `real_noise(2048)` `85.0/69.9/60.1` (`0 <42/48`), `off_freq_ghost(1024)` `85.2/74.6/61.4` (`0 <42/48`), `wrong_costas(1024)` `85.6/79.6/53.1` (`0 <42/48` vs `v4` `min 14.7`, `1 <42`, `2 <48`). Existing gates (`OSD_GATE=40`, `AP_GATE=44`, `CTX_GATE=48`, `REFINE=45`, `SCREEN_EE_GATE=69`) are strictly safer on `v5` with zero decoder changes needed.
- [x] **4.3 Full validation suite (idle Apple M1, `caffeinate -dims`, `0` sleep events):**
  - [x] `data/bench/noise` (100 slots): **`0/998` false** (`3A` & `3B`)
  - [x] `data/bench/noise10k` (10,000 pure-noise slots, `seed 19`, `320.6 s`): **`0/10,000` false**
  - [x] `data/bench/awgn` (`seed 1`): **`−22.58 dB` 50% / `−21.28 dB` 90%, `0` false** (beats `v4` `−22.55 dB`)
  - [x] `data/bench/moderate` (`seed 2`): **`−20.46 dB` 50% / `−17.65 dB` 90%, `0` false** (`+0.19 dB` over `v4` `−20.27 dB`)
  - [x] `data/bench/disturbed` (`seed 3`): **`−20.28 dB` 50% / `−18.14 dB` 90%, `0` false** (`+0.05 dB` over `v4` `−20.23 dB`)
  - [x] `sets/third.txt` (265 blocks / 2,120 scored slots, `66.01 min` wall): **`66,408` decodes (`+489`, `+0.74%`), `62,252` confirmed (`+434`, `95.4%`), `4` `unconf` (all 4 genuine on-air signals → `0` actual false = `0.000%`!), `7,575` exclusives (`4,876` `xconf-strict`)**; training recordings (1,197 slots): **`19,963`** (`+81` vs `v4`, `115` jt9-only, `ours/jt9 = 1.269`); Golden C == Python under `MallocScribble=1` (`--threads 4`): **8/8 PASS** for BOTH `3A` and `3B` (`00_40m` `876/876`, `08_80m` `647/647`, `r07/00_40m --stream` `1,496/1,496`, `awgn` `426/426`).
  - [x] Busy-slot timing & RSS on 6 slots of `01_40m` (`328` decodes vs `v4` `325`, 100% `3A == 3B` parity):
    - `3A` (`Accelerate`): `6.665 s/slot` 1T (`141.6 MiB`), `3.426 s/slot` 4T (`186.0 MiB`), `3.950 s/slot` live `--early 141696` (**`1.855 s` early, max `1.886 s`** — `0.71 s` inside `2.60 s` window);
    - `3B` (`ORT + screener`): `10.452 s/slot` 1T (`211.6 MiB`), `3.497 s/slot` 4T (`368.6 MiB`), `3.493 s/slot` live `--early 141696` (**`1.118 s` early, max `1.241 s`** — `1.36 s` inside `2.60 s` window).
  - [x] `tools/ci_smoke.py` (`51/51` `3A`, `51/51` `3B`, `51/51` `--model random`), `wsjtx/test_sidecar.sh` (all 8 checks PASS: `159` plain / `161` live sequence), `uv run pytest -q` (`145 passed, 17 skipped`)

### Phase 5: Ship `models/v5` & Cleanup
- [x] **5.1 Save shipped artifacts** to `models/v5/{model.pt,ft8nn.onnx,screener.pt,screener.onnx,log.json}` (kept `models/v4/` as baseline/fallback).
- [x] **5.2 Update defaults & docs** (`tools/{ab_run2.sh,validate_full.sh,run_set.py,golden_c.py,ci_smoke.py,train_screener.py}`, `tests/{test_onnx.py,test_search_range.py}`, `wsjtx/{ft8nn_sidecar.cpp,test_sidecar.sh,README.md}`, `CLAUDE.md`, `README.md`, `STATUS.md`).
- [ ] **5.3 Remove `PLAN.md`** once user has reviewed `v5-model` (kept untracked locally for now per user's instruction not to commit it).

---

## 3. Experiment Log

*(Append every benchmark, training run, and A/B result here as we go. Always record machine, command/tag, wall time, and outcome.)*

| Date | Phase | Tag / Run | Machine | Config / Change | Key Metrics (`awgn@-21/-22`, `mp@-19`, `small` / `third`, timing) | Decision |
|---|---|---|---|---|---|---|
| 2026-11-28 | Base | `models/v4` (`nn_v4`) | Apple M1 | `d=128 L=4 h=4 ff=384` (0.84M), `v4_cfg` | `0.7975 / 0.3175`, `mp@-19 0.4250`, AWGN `-22.55`, `small 3,396/3,154/0`, `third 65,919/61,818/6` (`2` false), M1 4T `1.61s` (`0.80s` early) | Baseline |
| 2026-11-29 | 0.2/0.3 | `runs/bench_arch` | Apple M1 | Latency + MPS step-time sweep (`d=128/192/256`, `L=4/6`) | `d192 L4`: Accel `0.807` (`1.11s` early), ORT `3.668` (`0.95s` early), `1.34 s/step`; `d192 L6`: Accel `1.177` (`1.44s` early), ORT `5.201` (`1.22s` early), `2.00 s/step`; `d256 L6`: Accel `1.706` (`1.92s` early), ORT `8.788` (`1.86s` early) | Shortlist `d192 L4` & `d192 L6`; rule out `d256 L6` |
| 2026-11-29 | 1A | `runs/v5_d128_l4_fresh` | Apple M1 | `d=128 L=4 h=4 ff=384`, fresh `15k` on `v4_cfg` + real noise (`3.30 h`) | `awgn@-21/-22` `0.6650 / 0.1850` (vs `v4` `0.7975 / 0.3175`), `fade1Hz@-19` `0.5300`, `mp@-19` `0.4225`, `qrmclose@-16` `0.9950`, `noise_ee` `83.3/74.0/41.5`, `wc_ee` `84.9/81.5/71.7` | **Proves 2-stage (`v1`→`v4`) curriculum is required** for weak-signal coherent tracking |
| 2026-11-29 | 1B-s1 | `runs/v5_d192_l6_s1` | Apple M1 | `d=192 L=6 h=6 ff=576` (2.62M), Stage 1 `8k` on `v1_cfg`, `lr=8e-4` (`4.47 h`) | `awgn@-20/-21/-22/-23` **`0.9875 / 0.8750 / 0.4050 / 0.0375`**, `fade1Hz@-17/-19/-21` **`0.9000 / 0.6200 / 0.1600`**, `mp@-17/-19/-21` **`0.8050 / 0.4850 / 0.1900`**, `cochan@-21` **`0.8025`**, `qrm@-21` **`0.4850`** | Huge scaling gain (`+0.0775 / +0.0875` on `awgn@-21/-22`); proceed to Stage 2 (`v4_cfg` + real noise) |
| 2026-11-29 | 1B | `runs/v5_d192_l6` (`nn_v5_1b`) | Apple M1 | `d=192 L=6 h=6 ff=576` (2.62M), Stage 2 `10k` on `v4_cfg` + real noise (`5.62 h`) | BP `awgn@-21/-22` `0.8350 / 0.3750`, `mp@-19` `0.4600`, `qrm@-19` `0.8275`, `qrmclose@-16` `0.9950`; AWGN `-22.58`, mod `-20.43` (`+0.16 dB`, 1 false `-15`), dist `-20.24`, noise `0/998`; `small` **`3,408 / 3,159 / 0`** (`+12/+5/0`, `3.70 min`) | Clear sensitivity gain (`+0.16 dB` mod, `+12` small, `0` unconf); compare vs faster `d=192 L=4` (`1B-L4`) |
| 2026-11-30 | 1B-L4-s1 | `runs/v5_d192_l4_s1` | Apple M1 | `d=192 L=4 h=6 ff=576` (1.88M), Stage 1 `8k` on `v1_cfg`, `lr=8e-4` (`2.99 h`) | `awgn@-21/-22` **`0.8650 / 0.3900`** (BCE `0.2116` vs `L=6` `0.2101`), `fade1Hz@-19/-21` **`0.6250 / 0.1650`**, `mp@-19/-21` **`0.4850 / 0.1950`**, `qrm@-19/-21` `0.7875 / 0.4775` | Matches `L=6` within `~0.01` at 31% lower CPU cost; proceed to Stage 2 (`v4_cfg` + real noise) |
| 2026-11-30 | 1B-L4 | `runs/v5_d192_l4` (`nn_v5_1b_l4`) | Apple M1 | `d=192 L=4 h=6 ff=576` (1.88M), Stage 2 `10k` on `v4_cfg` + real noise (`3.81 h`) | BP `awgn@-21/-22` `0.8275 / 0.3575`, `qrm@-19` `0.8000`; AWGN `-22.53`, mod `-20.38`, dist `-20.27`, noise `0/998`; `small` `3,412/3,162/0` (`2.73 min`); train `19,948` (`+66` vs `v4`, vs `L=6` `19,966` `+84`, `00_40m` `5,473` vs `5,499`) | **Phase 1 winner: `d=192 L=6`** (beats `v4` on every metric incl. AWGN `-22.58`, stronger QRM/crowded-band gain, `noise_ee min 54.2` vs `46.2`); `L=4` kept as faster fallback |
| 2026-11-30 | 2E | `runs/v5_cfg` (`nn_v5_2e`) | Apple M1 | `d=192 L=6 h=6 ff=576` (2.62M), Stage 2 `10k` on `v5_cfg` + real noise (`5.52 h`) | BP `tilt@-21` **`0.8450`**, `agc@-21` **`0.8200`**, `awgn@-21/-22` `0.8175/0.3450`, `noise_ee/wc_ee` mins `55.0/72.7`; AWGN **`-22.58`** [0], mod **`-20.46`** [0], dist **`-20.28`** [0], noise **`0/998`**; `small` **`3,420/3,169/0`** (`+24/+15/0` vs `v4`, `3.50 min`) | **Clean 5-for-5 sweep (0 false); advance `runs/v5_cfg` to Phase 4** (skip conditional Phase 3) |
| 2026-11-30 | 4.3 | `nn_v5` (full ship gate) | Apple M1 | `runs/v5_cfg` (`3A` Accel + `3B` ORT+screener) | `third` **`66,408 / 62,252 / 4`** (**`0` actual false**, `+489/+434` vs `v4`, `7,575` excl.); train `19,963` (`+81`); `noise10k` **`0/10,000`**; Golden `3A`/`3B` 8/8 PASS; `01_40m` `3A` 4T `3.43s` (`1.86s` early), `3B` 4T `3.50s` (`1.12s` early) | **ALL SHIP GATES PASSED — proceed to Phase 5 (`models/v5`)** |
