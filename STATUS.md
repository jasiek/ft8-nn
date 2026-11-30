# Status and plan (resume here)

## Ship `models/v5` (`SoftDemod` `d=192, L=6, h=6, ff=576`, `v5_cfg`, branch `v5-model`) — done 2026-11-30

*Autonomous branch loop on `v5-model` complete; back to asking before every commit and push.*

Saved shipped artifacts to `models/v5/{model.pt,ft8nn.onnx,screener.pt,screener.onnx,log.json}` (`2.62M` params, `10.49 MB` ONNX + `230 KB` companion `screener.onnx`, keeping `models/v4/` intact as baseline/fast fallback), updated defaults and docs across `tools/{ab_run2.sh,validate_full.sh,run_set.py,golden_c.py,ci_smoke.py,train_screener.py}`, `tests/{test_onnx.py,test_search_range.py}`, `wsjtx/{ft8nn_sidecar.cpp,test_sidecar.sh,README.md}`, `CLAUDE.md`, and `README.md`, rebuilt `wsjtx/build/ft8nn_sidecar`, and passed all final verification checks on the **8-core Apple M1**:
- **`wsjtx/test_sidecar.sh` (`models/v5/ft8nn.onnx`):** all 8 checks PASS (`159` plain, `161` live sequence, `36` early pass, `37` re-decode).
- **`tools/ci_smoke.py`:** `51/51` C == Python PASS for default `3A` (`models/v5`), `3B` (`FT8NN_BACKEND=ort FT8NN_SCREENER=1`), and `--model random`.
- **`uv run pytest -q`:** **`145 passed, 17 skipped`**.
- **Summary of `models/v5` vs shipped `models/v4` (`nn_v5` vs `nn_v4`, Apple M1, `0` sleep events):**
  - `sets/third.txt` (2,120 scored slots, unseen sites): **`66,408` decodes (`+489`, `+0.74%`, `+24.5%` vs `jt9`)**, **`62,252` confirmed (`+434`, `95.4%`)**, **`4` `unconf` (`0` actual false = `0.000%`, down from `2`)**, **`7,575` exclusives (`4,876` `xconf-strict`)**; pairwise `v4` vs `v5`: `1,033` `v5`-only (`868` conf / `165` active / **`0` unconf**) vs `551` `v4`-only (`463` conf / `86` active / `2` unconf).
  - `sets/small.txt` (128 scored slots): **`3,420 / 3,169 / 0`** (`+24 / +15 / 0`; `100.00%` `3A == 3B` parity).
  - Training recordings (1,197 slots): **`19,963`** (`+81`, `jt9-only 117 → 115`, `ours/jt9 = 1.269`).
  - Synthetic thresholds & noise (`0` false everywhere): AWGN **`−22.58 / −21.28 dB`** (`+0.03 dB`), Moderate Watterson **`−20.46 dB`** (`+0.19 dB`), Disturbed Watterson **`−20.28 dB`** (`+0.05 dB`), `noise` `0/998`, `noise10k` **`0/10,000`**.
  - Golden C == Python (`MallocScribble=1`, `--threads 4`): **8/8 PASS** across both `3A` and `3B`.
  - Busy `01_40m` timing & RSS (6 slots, `328` decodes vs `v4` `325`): `3A` `6.67s` 1T / `3.43s` 4T / `1.86s` early (max `1.89s`, `186 MiB`); `3B` `10.45s` 1T / `3.50s` 4T / `1.12s` early (max `1.24s`, `369 MiB`).
Next: ready for user review, merge of `v5-model` to `main`, optional deletion of local `PLAN.md`, and push (when approved).

## `models/v5` Phase 4.3: full validation & ship-gate pass (`nn_v5`, branch `v5-model`) — done 2026-11-30

Completed the full Phase 4.3 validation suite for `runs/v5_cfg` (`SoftDemod(d=192, L=6, h=6, ff=576)` `2.62M` params + `Screener(d=48, L=1, ff=144)` `53k` params) on the **8-core Apple M1** (`caffeinate -dims`, `0` Sleep/DarkWake events):
- **Off-air v2 validation set (`sets/third.txt`, 265 blocks / 2,120 scored slots across all 11 unseen runs `r02, r05–r14`, `66.01 min` wall, 6 workers, pooled with `jt9,jtdx,jtdx_deep,ft8lib`):**
  - **`66,408` decodes** (**`+489` (`+0.74%`)** vs `models/v4` `65,919`; **`+24.5%`** vs `jt9` `53,322`, **`+17.2%`** vs `jtdx` `56,642`, **`+11.9%`** vs `jtdx_deep` `59,340`);
  - **`62,252` confirmed (`95.4%`)** (**`+434` (`+0.70%`)** vs `models/v4` `61,818`; **`+22.8%`** vs `jt9`, **`+15.2%`** vs `jtdx`, **`+10.4%`** vs `jtdx_deep`);
  - **`4` `unconf`** (down from `6` in `v4`; all 4 are the exact 4 genuine multi-decoder on-air signals already verified in `STATUS.md`: `CQ D01GMW JO31`, `CQ DX IN80CE`, `<UA1AAP> R8QBH/1`, `DL1NB JO30` → **`0` actual false decodes out of `66,408` = `0.000%`**, down from `2` in `v4`);
  - **`7,575` exclusives** vs all 4 competitors (`+473` vs `v4` `7,102`), of which **`4,876` (`64.4%`)** are **`xconf-strict`** (`+286` vs `v4` `4,590`).
- **Training recordings (1,197 slots, 10 stations, `jt9` = `15,729`):** **`19,963` decodes** (**`+81`** vs `models/v4` `19,882`, `jt9-only 117 → 115`, `ours/jt9 = 1.269`, `96%` corroborated, `23.2 min` wall).
- **Synthetic thresholds & noise false-decode tests (`0` false everywhere):**
  - `data/bench/noise` (100 slots): **`0 / 998` false** (`3A` & `3B`);
  - `data/bench/noise10k` (10,000 pure-noise slots, `seed 19`, `320.6 s`): **`0 / 10,000` false**;
  - `data/bench/awgn` (`seed 1`): 50% **`−22.58 dB`** (`+0.03 dB` vs `v4` `−22.55`, `+1.27 dB` vs `jt9` `−21.31`) / 90% **`−21.28 dB`**, `0` false;
  - `data/bench/moderate` (`0.5 Hz / 1 ms`, `seed 2`): 50% **`−20.46 dB`** (`+0.19 dB` vs `v4` `−20.27`, `+1.06 dB` vs `jt9` `−19.40`) / 90% **`−17.65 dB`**, `0` false;
  - `data/bench/disturbed` (`1.0 Hz / 2 ms`, `seed 3`): 50% **`−20.28 dB`** (`+0.05 dB` vs `v4` `−20.23`, `+1.09 dB` vs `jt9` `−19.19`) / 90% **`−18.14 dB`**, `0` false.
- **Golden C == Python (`MallocScribble=1 MallocPreScribble=1`, `--threads 4`):** **8 / 8 PASS** (100% identical payload & fields) for **both `3A` (`Accelerate`) and `3B` (`FT8NN_BACKEND=ort` + `FT8NN_SCREENER=1`)**: `00_40m` `876/876`, `08_80m` `647/647`, unseen `r07/00_40m --stream` `1,496/1,496`, `awgn` (60 files) `426/426`.
- **Busy-slot timing & peak RSS (6 slots of `01_40m`, `328` decodes vs `v4` `325`, `100%` `3A == 3B` parity, Apple M1):**
  - `3A` (`Accelerate` AMX): `6.665 s/slot` 1T (`141.6 MiB`), `3.426 s/slot` 4T (`186.0 MiB`), `3.950 s/slot` live `--early 141696` (**`1.855 s` early, max `1.886 s`** — `0.71 s` inside WSJT-X's `2.60 s` budget);
  - `3B` (`ORT + screener.onnx`): `10.452 s/slot` 1T (`211.6 MiB`), `3.497 s/slot` 4T (`368.6 MiB`), `3.493 s/slot` live `--early 141696` (**`1.118 s` early, max `1.241 s`** — `1.36 s` inside WSJT-X's `2.60 s` budget).
Next: **Phase 5** — save `models/v5/{model.pt,ft8nn.onnx,screener.pt,screener.onnx,log.json}`, update defaults & docs, and run `tools/ci_smoke.py`, `wsjtx/test_sidecar.sh`, and `uv run pytest -q`.

## `models/v5` Phase 4.1 & 4.2: companion screener (`100.00%` parity) & calibration tail audit (branch `v5-model`) — done 2026-11-30

Updated `tools/train_screener.py` with `--cfg v5` and distilled `runs/v5_cfg/model.pt` into `runs/v5_cfg/screener.pt` (`model.Screener(d=48, layers=1, ff=144)`, `245,712` training-recording multi-pass/early hypotheses + `v5_cfg` synthetic + `train_bank_v4.npy`, `3,000` steps, final loss `1.9534`), exported `runs/v5_cfg/screener.onnx` (`0.24 MB`, `max diff 5.34e-05`), and ran the `3B` parity check + Phase 4.2 calibration tail audit on the **8-core Apple M1**:
- **4.1 `3B` (`FT8NN_BACKEND=ort` + `screener.onnx`) parity vs `3A` (`Accelerate`):**
  - `data/bench/noise` (100 slots, `FT8NN_SCREENER=1`): **`0 / 998` false**;
  - `sets/small.txt` (16 blocks / 128 scored slots): **`3,420` decodes / `3,169` confirmed / `0` `unconf`** — **`100.00%` (`3,420 / 3,420`) parity** with `3A`, in **`3.36 min`** wall (`7.22 s/slot/worker`, actually faster than `3A`'s `3.50 min` thanks to cleaner noise rejection!).
- **4.2 Calibration tail stress tests (`exp_err`, higher = safer; `v5` vs `v4`):**
  - `real_noise` (2,048 segs, `mean / p01 / min`): `v4` `82.7 / 68.5 / 60.0` → **`v5` `85.0 / 69.9 / 60.1`** (`0` `<42`, `0` `<48`);
  - `off_freq_ghost` (1,024 segs): `v4` `81.2 / 63.9 / 53.1` → **`v5` `85.2 / 74.6 / 61.4`** (`+10.7` p01, `+8.3` min, `0` `<42/48`);
  - `wrong_costas` (1,024 segs): `v4` `82.3 / 72.5 / 14.7` (`1 <42`, `2 <48`) → **`v5` `85.6 / 79.6 / 53.1`** (`+38.4` min, **`0 <42/48`**).
  - Existing decoder gates (`OSD_GATE=40`, `AP_GATE=44`, `CTX_GATE=48`, `REFINE=45`, `SCREEN_EE_GATE=69`) require zero changes.
Next: **Phase 4.3** full validation suite (busy `01_40m` timing & RSS, `sets/third.txt` 2,120 scored slots, training recordings 1,197 slots, `noise10k` 10,000 slots, golden C == Python under `MallocScribble` for both `3A` & `3B`, `ci_smoke.py`, `wsjtx/test_sidecar.sh`, `pytest`).

## `models/v5` Phase 2E: `v5_cfg` training & 5-benchmark clean sweep (`runs/v5_cfg`, tag `nn_v5_2e`, branch `v5-model`) — done 2026-11-30

Trained `runs/v5_cfg` (`SoftDemod(d=192, L=6, h=6, ff=576)`, `2.62M` params, `10.49 MB` ONNX, `max |onnx - torch| = 2.34e-05`, sign agreement `1.000000`) from `runs/v5_d192_l6_s1/model.pt` for `10,000` steps (`lr=4e-4`, `--cfg v5 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`, `19,882 s` = `5.52 h` on the **8-core Apple M1**, `caffeinate -dims`, `0` Sleep/DarkWake events) and ran full A/B vs `nn_v5_1b` (`v4_cfg`) and shipped `models/v4`:
- **Synthetic BP (`train.py` eval, 400 frames):**
  - `tilt@-19 / -21`: `v4` `0.80 / 0.55`, `1B` `0.80 / 0.56` → **`1.0000 / 0.8450`** (**`+0.285`** at `-21 dB`, matching clean AWGN);
  - `agc@-19 / -21`: `v4` `0.98 / 0.26`, `1B` `0.99 / 0.38` → **`0.9975 / 0.8200`** (**`+0.44`** vs `1B`, **`+0.56`** vs `v4`);
  - `awgn@-21 / -22`: **`0.8175 / 0.3450`** (vs `v4` `0.7975 / 0.3175`); `qrm@-19 / -21`: **`0.8225 / 0.4675`**; `cochan@-21`: **`0.7775`**; `qrmclose@-16`: **`0.9925`**; `gainburst@-14`: **`0.8025`**;
  - Negative calibration (strictest yet): `noise_ee` **`84.1 / 75.5 / 55.0`** (vs `v4` `81.1 / 71.5 / 48.7`), `wc_ee` **`85.5 / 82.6 / 72.7`** (vs `v4` `82.3 / 78.2 / 60.9`), `noise_imp_ee` **`82.8 / 73.1 / 64.1`**.
- **Full-decoder A/B (clean 5-for-5 sweep, `0` false across all 5 sets, Apple M1, `0` sleep events):**
  - `sets/small.txt` (16 blocks / 128 scored slots, C `ft8nn_cli` `Accelerate`): **`3,420` decodes / `3,169` confirmed / `0` `unconf`** (**`+24 dec (+0.71%), +15 conf, 0 unconf`** vs `models/v4` `3,396 / 3,154 / 0`; `+12 / +10` over `nn_v5_1b`, `3.50 min` wall);
  - `data/bench/noise` (100 slots): **`0 / 998` false**;
  - `data/bench/awgn` (seed 1): 50% **`−22.58 dB`** (`+0.03 dB` vs `v4` `−22.55`, `-22 dB`: `73.7% → 76.8%`) / 90% **`−21.28 dB`**, **`0` false**;
  - `data/bench/moderate` (0.5 Hz / 1 ms, seed 2): 50% **`−20.46 dB`** (**`+0.19 dB`** vs `v4` `−20.27`, `+1.06 dB` vs `jt9`), 90% **`−17.65 dB`**, **`0` false** (eliminated `1B`'s `-15 dB` false decode);
  - `data/bench/disturbed` (1.0 Hz / 2 ms, seed 3): 50% **`−20.28 dB`** (**`+0.05 dB`** vs `v4` `−20.23`, `+1.09 dB` vs `jt9`), 90% **`−18.14 dB`**, **`0` false**.
- **Phase 3 conditional gate:** Skipped `3A` (`conv_k=7`, unneeded given stacked `conv_k=5` + 6 global attention layers), ruled out `3B` (band-edge loss already solved by `2A`), and ruled out `3C` (pseudo-labeling false-decode risk).
Next: **Phase 4** — `4.1` retrain companion `screener.pt`/`screener.onnx` on `runs/v5_cfg` + `v5_cfg`, `4.2` gate/calibration stress audit, and `4.3` full validation suite (`noise10k`, `sets/third.txt`, training recordings, golden C == Python under `MallocScribble` for both `3A` & `3B`, busy `01_40m` timing & RSS, `ci_smoke`, `test_sidecar`, `pytest`).

## `models/v5` Phase 2A–2D: `v5_cfg` passband tilt, AGC pumping & wider multipath (`ft8nn/synth_bb.py`, `train.py`, `tests/test_synth_bb.py`, branch `v5-model`) — done 2026-11-30

Implemented `v5_cfg()` in `ft8nn/synth_bb.py`, exposed `--cfg v5` and new `tilt`, `agc`, and `noise_imp_ee` validation checks in `train.py`, and added unit tests in `tests/test_synth_bb.py` (`4 passed in 1.11s`):
- **2A (`tilt_p=0.25`, `tilt_db=12.0`, `rolloff_frac=0.3`):** applies linear spectral tilt (`±12 dB` across the 50 Hz FT8 passband) or steep band-edge filter skirts (modelling KiwiSDR `<300 Hz` / `>2700 Hz` rolloff) consistently to the full received baseband (`sig + qrm + noise`, including negative rows).
- **2B (`agc_p=0.20`, `agc_db=(4.0, 14.0)`, `agc_hz=(0.2, 1.5)`):** applies smooth 2-tone receiver AGC pumping envelopes across the full passband (`sig + qrm + noise`, including negative rows).
- **2C (`multipath_p=0.35`, `multipath_delay_max=0.8` = `4.0 ms`):** wider 2-ray Watterson multipath mix (up from `0.25` / `3.0 ms`), keeping `costas_att_p=0.0` and `random_data=True`.
- **2D (`neg_p=0.06`, `neg_wrong_costas_p=0.25`):** negative-row calibration extended to tilted + AGC-pumped noise (`noise_imp_ee`).
- **Baseline eval on the new channels (`train.py --eval-only`) exposed major blind spots in both `models/v4` and `1B` (`d=192, L=6`):**
  - `tilt@-19 / -21`: `v4` `0.80 / 0.55`, `1B` `0.80 / 0.56` (`−0.28` drop vs clean `awgn@-21` `0.835`);
  - `agc@-19 / -21`: `v4` `0.98 / 0.26`, `1B` `0.99 / 0.38` (`−0.45` drop vs clean `awgn@-21` `0.835`);
  - `noise_imp_ee` (`mean / p05 / min`): `v4` `79.3 / 73.2 / 63.7`, `1B` `82.4 / 74.9 / 66.6`.
Next: **Phase 2E** — train `runs/v5_cfg` (`d=192, L=6, h=6, ff=576`, initialized from `runs/v5_d192_l6_s1/model.pt`, `10,000` steps, `lr=4e-4`, `--cfg v5 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`, est. ~5.7 h on Apple M1), then A/B against `nn_v5_1b` and `models/v4`.

## `models/v5` Phase 1 decision gate: `d=192, L=6` selected over `d=192, L=4` (`nn_v5_1b` vs `nn_v5_1b_l4`, branch `v5-model`) — done 2026-11-30

Completed Stage 2 (`10,000` steps, `lr=4e-4`, `13,710 s` = `3.81 h` on Apple M1, `0` sleep events, `7.52 MB` ONNX, `max |onnx - torch| = 2.00e-05`, sign agreement `1.000000`) and full A/B for `d=192, L=4, h=6, ff=576` (`nn_v5_1b_l4`), plus a 1,197-slot training-recordings head-to-head (`c/build/ft8nn_cli` `Accelerate`, 6 workers) comparing `d=192, L=4` vs `d=192, L=6` vs shipped `models/v4` (`d=128, L=4`):
- **Training recordings (1,197 slots, 10 stations, `jt9` = `15,729`):**
  - `models/v4` (`nn_v4_cpu`): `19,882` decodes (`117` jt9-only, `ours/jt9 = 1.264`).
  - `nn_v5_1b_l4` (`d=192 L=4`): `19,948` decodes (**`+66`**, `114` jt9-only, `ours/jt9 = 1.268`, `96%` corrob., `18.1 min`; busy `00_40m`: `5,473`, `29` jt9-only).
  - **`nn_v5_1b` (`d=192 L=6`):** **`19,966` decodes (`+84` vs `v4`, `+18` vs `L=4`, `114` jt9-only, `ours/jt9 = 1.269`, `96%` corrob., `24.2 min`; busy `00_40m`: `5,499`, `+26` over `L=4`, `23` jt9-only)**.
- **Full-decoder A/B summary (`nn_v5_1b_l4` vs `nn_v5_1b` vs `models/v4`):**
  - `noise` (100 slots): `0/998` for all three.
  - `awgn` 50% / 90%: `v4` `−22.55 / −21.29` · `L=4` `−22.53 / −21.26` (misses `−22.55` gate) · **`L=6` `−22.58 / −21.27`**.
  - `moderate` Watterson 50%: `v4` `−20.27` · `L=4` `−20.38` (`+0.11 dB`, `1` false `-15 dB` same `000000_000288.wav` `osd`) · **`L=6` `−20.43` (`+0.16 dB`, `1` false same file)**.
  - `disturbed` Watterson 50%: `v4` `−20.23` · **`L=4` `−20.27` (`+0.04 dB`)** · `L=6` `−20.24` (`+0.01 dB`), both `0` false.
  - `sets/small.txt` (128 scored slots): `v4` `3,396 / 3,154 / 0` (`1.99 min`) · `L=4` `3,412 / 3,162 / 0` (`2.73 min`) · `L=6` `3,408 / 3,159 / 0` (`3.70 min`).
  - Synthetic BP (`train.py` eval): `L=6` leads `L=4` on `awgn@-21/-22` (`0.835/0.375` vs `0.828/0.358`), `qrm@-19` (`0.828` vs `0.800`), `cochan@-21` (`0.778` vs `0.730`), and `noise_ee min` (`54.2` vs `46.2`).
- **Decision:** Advance **`d=192, L=6, h=6, ff=576`** (`2.62M` params, `10.49 MB` ONNX; M1 4T early pass `1.44 s` Accel / `1.22 s` ORT+scr, comfortably inside `1.8 s` target / `2.60 s` WSJT-X window) to Phase 2. Keep `d=192, L=4` as a documented faster fallback.
Next: **Phase 2** — implement `v5_cfg` (`2A` passband tilt/rolloff, `2B` smooth AGC/QSB envelope, `2C` wider multipath mix, `2D` negative calibration audit) in `ft8nn/synth_bb.py`, `train.py`, and `tests/test_synth_bb.py`, then train **2E** (`runs/v5_cfg`).

## `models/v5` Phase 1B-L4 Stage 1: `d=192, L=4` weak-signal pretraining (`runs/v5_d192_l4_s1`, branch `v5-model`) — done 2026-11-30

Pretrained `SoftDemod(d=192, L=4, h=6, ff=576)` (`1.88M` params) for `8,000` steps on `--cfg v1` (`lr=8e-4`, cosine decay, `--seed 1`) on the **8-core Apple M1** (`10,756 s` = `2.99 h`, `caffeinate -dims`, `0` Sleep/DarkWake events).
- Captures virtually all of `d=192, L=6`'s Stage 1 scaling gain at **31% lower inference CPU cost** (`0.807` vs `1.177 ms/hyp` Accel):
  - `awgn@-20 / -21 / -22 / -23`: **`0.9825 / 0.8650 / 0.3900 / 0.0325`** (BCE `0.2116` at `-21` vs `L=6` `0.2101`);
  - `fade1Hz@-17 / -19 / -21`: **`0.8950 / 0.6250 / 0.1650`** (ahead of `L=6` `0.6200 / 0.1600` at `-19/-21`);
  - `multipath@-17 / -19 / -21`: **`0.7950 / 0.4850 / 0.1950`** (tied/ahead of `L=6` `0.4850 / 0.1900`);
  - `qrm@-19 / -21`: **`0.7875 / 0.4775`**, `cochan@-21`: **`0.7775`**.
Next: **Phase 1B-L4 Stage 2** (`runs/v5_d192_l4`, `--init runs/v5_d192_l4_s1/model.pt --cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --steps 10000 --lr 4e-4 --seed 1`, est. ~3.7 h on M1), then ONNX export & full A/B (`sets/small.txt`, `noise`, `awgn`, `moderate`, `disturbed`) to decide between `L=4` and `L=6`.

## `models/v5` Phase 1B: `d=192, L=6` Stage 2 + off-air & synthetic A/B (`runs/v5_d192_l6`, tag `nn_v5_1b`, branch `v5-model`) — done 2026-11-30

Completed Stage 2 fine-tuning of `SoftDemod(d=192, L=6, h=6, ff=576)` (`2.62M` params, `10.49 MB` ONNX, `max |onnx - torch| = 3.30e-05`, sign agreement `1.000000`) from `runs/v5_d192_l6_s1/model.pt` (`10,000` steps, `lr=4e-4`, `--cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`, `20,227 s` = `5.62 h` on the **8-core Apple M1**, `caffeinate -dims`, `0` Sleep/DarkWake events) and ran full A/B evaluation vs shipped `models/v4` (`d=128, L=4`):
- **Synthetic BP (`train.py` eval, 400 frames):** beats `models/v4` across every channel and negative calibration metric:
  - `awgn@-20 / -21 / -22 / -23`: `0.9575 / 0.7975 / 0.3175 / 0.0300` → **`0.9700 / 0.8350 / 0.3750 / 0.0350`** (`+0.0375 / +0.0575` at `-21/-22 dB`);
  - `fade1Hz@-17 / -19 / -21`: `0.8750 / 0.5750 / 0.1100` → **`0.8700 / 0.6000 / 0.1350`**;
  - `multipath@-17 / -19 / -21`: `0.7500 / 0.4250 / 0.1625` → **`0.7625 / 0.4600 / 0.1650`** (`+0.035` at `-19 dB`);
  - `cochan@-21`: `0.7300` → **`0.7775`**, `qrm@-19 / -21`: `0.7650 / 0.4325` → **`0.8275 / 0.4650`** (`+0.0625`), `qrmclose@-16`: `0.9550` → **`0.9950`**, `strong@0/15`: `1.00 / 1.00`;
  - `noise_ee` (`mean / p05 / min`): `81.1 / 71.5 / 48.7` → **`83.9 / 75.4 / 54.2`**; `wc_ee`: `82.3 / 78.2 / 60.9` → **`85.4 / 82.4 / 69.9`**.
- **Full-decoder benchmarks (Apple M1, 6 workers, `0` sleep events):**
  - `data/bench/noise` (100 slots): **`0 / 998` false**;
  - `data/bench/awgn` (seed 1): 50% **`−22.58 dB`** (`+0.03 dB` vs `v4` `−22.55`), 90% **`−21.27 dB`** (vs `−21.29`), **`0` false**;
  - `data/bench/moderate` (0.5 Hz / 1 ms, seed 2): 50% **`−20.43 dB`** (**`+0.16 dB`** vs `v4` `−20.27`), 90% **`−17.61 dB`** (vs `−17.70`), `1` false at `-15 dB` (off-DT `dt=1.76` `osd` `nhard=38` CRC collision);
  - `data/bench/disturbed` (1.0 Hz / 2 ms, seed 3): 50% **`−20.24 dB`** (`+0.01 dB` vs `v4` `−20.23`), 90% **`−18.14 dB`** (vs `−18.19`), **`0` false**;
  - `sets/small.txt` (16 blocks / 128 scored slots, C `ft8nn_cli` `Accelerate`): **`3,408` decodes / `3,159` confirmed / `0` `unconf`** vs `models/v4`'s `3,396 / 3,154 / 0` (**`+12` decodes `+0.35%`, `+5` confirmed, `0` unconf**; `3.70 min` wall vs `1.99 min`).
Next: **Phase 1B-L4** (`runs/v5_d192_l4_s1` → `runs/v5_d192_l4`, `d=192, L=4, h=6, ff=576`, `1.88M` params, `31%` faster than `L=6` and `< 10 s` 1T on both Accelerate and ORT+screener) using the identical 2-stage curriculum (`8k v1` → `10k v4` + real noise) to complete the Phase 1 sensitivity-per-millisecond decision gate before Phase 2.

## `models/v5` Phase 1B Stage 1: `d=192, L=6` weak-signal pretraining (`runs/v5_d192_l6_s1`, branch `v5-model`) — done 2026-11-29

Pretrained `SoftDemod(d=192, L=6, h=6, ff=576)` (`2.62M` params) for `8,000` steps on `--cfg v1` (`lr=8e-4`, cosine decay, `--seed 1`) on the **8-core Apple M1** (`16,100 s` = `4.47 h`, `caffeinate -dims`, `0` Sleep/DarkWake events).
- Massive capacity gain across every weak-signal synthetic benchmark vs shipped `models/v4` (`d=128, L=4`):
  - `awgn@-20 / -21 / -22 / -23`: `0.9575 / 0.7975 / 0.3175 / 0.0300` → **`0.9875 / 0.8750 / 0.4050 / 0.0375`** (**`+0.0775 / +0.0875`** at `-21 / -22 dB`, BCE `0.2258 → 0.2101`, `0.3079 → 0.2904`);
  - `fade1Hz@-17 / -19 / -21`: `0.8750 / 0.5750 / 0.1100` → **`0.9000 / 0.6200 / 0.1600`** (**`+0.045 / +0.050`** at `-19 / -21 dB`);
  - `multipath@-17 / -19 / -21`: `0.7500 / 0.4250 / 0.1625` → **`0.8050 / 0.4850 / 0.1900`** (**`+0.055 / +0.060`** before multipath training);
  - `cochan@-21`: `0.7300` → **`0.8025`** (`+0.0725`), `qrm@-21`: `0.4325` → **`0.4850`** (`+0.0525`).
Next: **Phase 1B Stage 2** (`runs/v5_d192_l6`, `--init runs/v5_d192_l6_s1/model.pt --cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --steps 10000 --lr 4e-4 --seed 1`, est. ~5.6 h on M1), then ONNX export and `SET=small tools/ab_run2.sh nn_v5_1b`.

## `models/v5` Phase 1A: fresh-from-scratch `v4_cfg` control (`runs/v5_d128_l4_fresh`, branch `v5-model`) — done 2026-11-29

Trained `SoftDemod(d=128, L=4, h=4, ff=384)` from scratch for `15,000` steps (`lr=1e-3`, cosine decay, `--cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5 --seed 1`) on the **8-core Apple M1** (`11,865 s` = `3.30 h`, `caffeinate -dims`, `0` Sleep/DarkWake events) to isolate fresh `v4_cfg` training vs `models/v4`'s historical `v1→v2→v3→v4` curriculum (`24,000` cumulative steps).
- **Strong / close-QRM / wrong-Costas calibration improved vs `models/v4`:** `qrmclose@-16` `0.9550 → 0.9950` (BCE `0.1574 → 0.1295`), `strong@0/15` `0.9975/1.0000 → 1.0000/1.0000`, `wc_ee` `mean/p05/min` `82.3/78.2/60.9 → 84.9/81.5/71.7`.
- **Weak-signal coherent tracking dropped sharply without `v1` pretraining:** `awgn@-20/-21/-22/-23` `0.9575/0.7975/0.3175/0.0300 → 0.9225/0.6650/0.1850/0.0125` (**`−0.1325`** at `-21/-22 dB`, BCE `0.2258 → 0.2485`), `fade1Hz@-19` `0.5750 → 0.5300`, `multipath@-19/-21` `0.4250/0.1625 → 0.4225/0.1325`, `cochan@-21` `0.7300 → 0.6650`, `qrm@-21` `0.4325 → 0.3500`, `noise_ee` `81.1/71.5/48.7 → 83.3/74.0/41.5`.
- **Takeaway:** Starting straight on `v4_cfg` + `real_noise_p=0.5` (`30%` strong, `50%` real noise, up to `3×` QRM, multipath, `5%` negative rows) dilutes clean weak-signal examples too heavily from step 0 for the transformer to learn deep coherent carrier-phase tracking across 79 symbols.
Next: **Phase 1B** (`d=192, L=6, h=6, ff=576`, `2.62M` params) using a **2-stage curriculum**: Stage 1 (`runs/v5_d192_l6_s1`, `--cfg v1`, `8,000` steps, `lr=8e-4`) → Stage 2 (`runs/v5_d192_l6`, `--cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5`, `10,000` steps, `lr=4e-4`).

## `models/v5` Phase 0: `--heads`, CPU budget envelope & MPS step timing (branch `v5-model`) — done 2026-11-29

*Autonomous branch loop active (user-approved 2026-11-29): all work on this Apple M1 on branch `v5-model`, committing after every step of `PLAN.md` without asking, stopping only if blocked or when user input/review is needed; never push without asking.*

Completed Phase 0 of `PLAN.md` on the **8-core Apple M1** (`0` Sleep/DarkWake events in `pmset -g log`):
- **0.1 (`train.py`, `tests/test_onnx.py`):** exposed `--heads` (default `4`, passed into `SoftDemod` `arch` dict) and added `test_scaled_arch_export_and_accel` verifying `(d=192, L=6, h=6, ff=576)` round-trips cleanly across PyTorch, ONNX Runtime, and `c/src/nn_accel.c` (`max |diff| < 1e-3`, `2 passed`).
- **0.2 (CPU latency & RSS envelope on 6 busy `01_40m` slots, ~54 decodes/slot, calibrated against trained `models/v4`: `~4,437 hyps/slot`, `1.85 s` non-NN 1T, `screener.onnx = 0.181 ms/hyp`, `36.6%` ORT+screener effective pass fraction):**
  - `d=128, L=4, h=4, ff=384` (`0.84M`, `3.38 MB`, `v4` baseline): `Accel 0.469 ms/hyp` (`3.93s 1T / 1.61s 4T / 0.80s early`, `155 MiB`), `ORT 1.837 ms/hyp` (`5.63s 1T / 1.83s 4T / 0.62s early`, `291 MiB`).
  - `d=192, L=4, h=6, ff=576` (`1.88M`, `7.52 MB`): `Accel 0.807 ms/hyp` (`5.43s 1T / 2.22s 4T / 1.11s early`, `183 MiB`), `ORT 3.668 ms/hyp` (`8.60s 1T / 2.80s 4T / 0.95s early`, `285 MiB`) — **shortlisted**.
  - `d=192, L=6, h=6, ff=576` (`2.62M`, `10.49 MB`): `Accel 1.177 ms/hyp` (`7.07s 1T / 2.89s 4T / 1.44s early`, `189 MiB`), `ORT 5.201 ms/hyp` (`11.09s 1T / 3.60s 4T / 1.22s early`, `273 MiB`) — **shortlisted** (`early` well inside `1.8 s` target; `ORT+scr` 1T slightly > `10 s`).
  - `d=256, L=6, h=8, ff=768` (`4.64M`, `18.57 MB`): `Accel 1.706 ms/hyp` (`9.42s 1T / 3.85s 4T / 1.92s early`, `190 MiB`), `ORT 8.788 ms/hyp` (`16.91s 1T / 5.49s 4T / 1.86s early`, `277 MiB`) — **ruled out** (`early > 1.8 s` on both backends; `ORT+scr` 1T `16.9 s`).
- **0.3 (MPS training step time on Apple M1, `batch=512`, `workers=6`, `--cfg v4 --noise-bank data/noise/train_bank_v4.npy --real-noise-p 0.5`):**
  - `d=128, L=4`: `0.81 s/step` (~`3.6 h` for `15,000` steps); `d=192, L=4`: `1.34 s/step` (~`5.8 h`); `d=192, L=6`: `2.00 s/step` (~`8.6 h`).
Next: Phase 1A (`runs/v5_d128_l4_fresh`, `15,000` steps) and Phase 1B (`runs/v5_d192_l6`, `15,000` steps).

## v2 validation set sync (`6a95807`), 5-decoder comparison, & `README.md` rewrite — done 2026-11-28

Removed completed CPU roadmap `PLAN.md`, updated `datasets/ft8-validation-set` submodule to `6a95807` (unpacking and manifest-verifying all `7,819 / 7,819` files across `runs/r02` and `runs/r05`–`r14`), synced `collect/verify.py` (27/27 unit tests passing) and `collect/runs/r02,r05..r14`, added unified block-set runner `tools/run_set.py` (with LPT block scheduling), updated `tools/{compare_decoders.py,ab_run2.sh,validate_full.sh}`, rewrote `README.md` around current `models/v4` (`libft8nn`) measurements, and audited/reconciled all 10 tracked `.md` files (`CLAUDE.md`, `README.md`, `STATUS.md`, `wsjtx/README.md`, and `docs/*.md`) against the current codebase and v2 validation set.

- **Watterson fading re-measured on shipped `models/v4` (`bench/make_set.py` seeds 2 & 3, 8-core Apple M1, `6` workers, `caffeinate -dims`):**
  - **Moderate fading (`0.5 Hz / 1 ms`, 390 slots):** 50% **`−20.27 dB`** / 90% **`−17.70 dB`**, `0` false decodes (**`+0.87 dB`** over `jt9 -d 3` `−19.40 dB`, `+0.15 dB` over `models/v3` `−20.12 dB`).
  - **Disturbed fading (`1.0 Hz / 2 ms`, 450 slots):** 50% **`−20.23 dB`** / 90% **`−18.19 dB`**, `0` false decodes (**`+1.04 dB`** over `jt9 -d 3` `−19.19 dB`, `+0.07 dB` over `models/v3` `−20.16 dB`).
  - Together with AWGN (**`−22.55 dB`** 50% / **`−21.29 dB`** 90%, **`+1.24 dB`** over `jt9` `−21.31 dB`, `0` false), all synthetic rows in `README.md` are now `models/v4`.
- **5-decoder off-air comparison on `sets/small.txt` (16 blocks, 160 decoded / 128 scored slots across 10 runs, all 10 bands & 6 continents; 8-core Apple M1, `6` workers, `caffeinate -dims`, 0 sleep events):**
  - `ft8lib` (`decode_ft8`): `1,545` decodes (`−44.6%`), `1,475` confirmed (`97.1%`), `0` `unconf`, `0.02 min` wall (`0.04 s/slot/core`).
  - `jt9 -8 -d 3` (WSJT-X 3.0.2): `2,789` decodes, `2,633` confirmed (`96.1%`), `2` `unconf`, `1.91 min` wall (`3.48 s/slot/core`).
  - `jtdx` (`2a0e2be` defaults): `2,970` decodes (`+6.5%`), `2,819` confirmed (`+7.1%`, `95.6%`), `0` `unconf`, `2.34 min` wall (`4.30 s/slot/core`).
  - `jtdx_deep` (`-w -c 3 -s 2`): `3,128` decodes (`+12.2%`), `2,953` confirmed (`+12.2%`, `95.1%`), `2` `unconf`, `18.29 min` wall (`31.85 s/slot/core`).
  - **`nn_v4` (`c/build/ft8nn_cli` `3A`):** **`3,396` decodes (`+21.8%` vs `jt9`, `+14.3%` vs `jtdx`, `+8.6%` vs `jtdx_deep`)**, **`3,154` confirmed (`+19.8%` vs `jt9`, `+11.9%` vs `jtdx`, `+6.8%` vs `jtdx_deep`)**, **`0` `unconf`**, `1.99 min` wall (**`3.22 s/slot/core`**); `359` exclusives (`194` `xconf-strict`, remaining `165` all `slot` `116` + `active` `49`, `0` `unconf`). Matches `ft8-validation-set` Phase 5b reference counts (`2,789 / 1,545 / 2,970 / 3,396`) identically.
- **5-decoder off-air comparison on `sets/third.txt` (265 blocks, 2,650 decoded / 2,120 scored slots across all 11 runs `r02, r05–r14`; 8-core Apple M1, `6` workers, `caffeinate -dims`, 0 sleep events):**
  - `ft8lib`: `29,780` decodes (`−44.2%`), `28,556` confirmed (`97.9%`), `0` `unconf`, `0.17 min` wall (`0.02 s/slot/core`).
  - `jt9 -8 -d 3`: `53,322` decodes, `50,673` confirmed (`96.9%`), `44` `unconf` (`41` exclusive random), `27.05 min` wall (`3.66 s/slot/core`).
  - `jtdx` defaults: `56,642` decodes (`+6.2%`), `54,030` confirmed (`+6.6%`, `96.3%`), `5` `unconf`, `32.44 min` wall (`4.39 s/slot/core`).
  - `jtdx_deep` (`-w -c 3 -s 2`): `59,340` decodes (`+11.3%`), `56,369` confirmed (`+11.2%`, `95.9%`), `20` `unconf` (`17` random incl. 4 `DE ... TU` double hallucinations), `244.02 min` wall (`33.05 s/slot/core`).
  - **`nn_v4` (`c/build/ft8nn_cli` `3A`):** **`65,919` decodes (`+23.6%` vs `jt9`, `+16.4%` vs `jtdx`, `+11.1%` vs `jtdx_deep`)**, **`61,818` confirmed (`+22.0%` vs `jt9`, `+14.4%` vs `jtdx`, `+9.7%` vs `jtdx_deep`)**, **`6` `unconf`** (4 genuine on-air signals: 4-decoder BP matches `CQ D01GMW JO31` & `CQ DX IN80CE`, 3-decoder QSO partner `<UA1AAP> R8QBH/1`, and active `DL1NB`'s free-text `DL1NB JO30` → **only `2` actual false decodes = `0.003%`**), **`29.77 min` wall (`4.04 s/slot/core`, `8.2×` faster than `jtdx_deep`)**; **`7,102` exclusives**, **`4,590` (`64.6%`) `xconf-strict`** (`4 Hz / 0.2 s` on another SDR ≥50 km away).
*(Note: all sections below in this file were measured on the archived v1 validation runs 1–4 before the 2026-11-28 submodule bump.)*

## Neural inference acceleration (CPU roadmap Tier 3: 3A on Mac, 3B elsewhere) — done 2026-11-27 (tag `nn_v4_scr` for 3B)

Addressed the ~83% post-Tier-2 `SoftDemod` CPU share on both macOS (Option 3A) and Linux/Windows ONNX Runtime (Option 3B), plus capped `NN_BATCH = 32` and reused `c->hyps_buf` across passes to eliminate multi-pass `50–95 MB` VM churn:
- **3A — Native macOS `Accelerate` (`cblas_sgemm` AMX) + ARM NEON backend (`c/src/nn_accel.c`, `c/{Makefile,src/decode.c}`, `wsjtx/Makefile`):**
  parses float32 initializers directly from `ft8nn.onnx` (falling back to ONNX Runtime automatically for non-`SoftDemod` graphs or `FT8NN_BACKEND=ort`), runs `SoftDemod` in thread-local scratch with `VECLIB_MAXIMUM_THREADS=1`, and skips opening an `OrtSession` on macOS (`1.832 -> 0.448 ms/hyp` = **4.09× faster** NN on M1, `max |accel - ort| = 6.68e-6`, 100% sign agreement, **zero decode changes** vs `nn_v4_cpu`).
- **3B — Direct-`exp_err` ONNX pre-screener cascade on Linux/Windows (`ft8nn/{model,nn_metric,decoder}.py`, `tools/{train_screener,export_onnx}.py`, `models/v4/screener.{pt,onnx}`, `c/src/decode.c`):**
  Run-1 probing showed a 1-layer bit-LLR student inflates `exp_err` to `~75` under QRM when individual Gray-coded bits are ambiguous, so we trained `model.Screener(d=48, layers=1, ff=144)` (`53k` params, `230 KB` `screener.onnx`, `0.183 ms/hyp` in ORT = **10× faster** than `v4`) on training-recording multi-pass + `v4_cfg` + truncated early-pass hypotheses (`data/noise/train_bank_v4.npy`) with an asymmetric Huber + binary gate loss to predict `v4`'s `exp_err` directly. Main candidate-search passes gate full `v4` at `SCREEN_EE_GATE = 69.0`, while targeted post-stages (`cochannel`, `refine`, `repeat`) always run unscreened `v4` (`repeat` correlates whole codewords at `-26 dB` where `v4` `exp_err` is `~75`). Active by default on non-macOS (`FT8NN_BACKEND=ort` in C and `FT8NN_SCREENER=1` in Python test it on macOS; `tools/export_onnx.py` auto-exports sibling `screener.onnx` for Linux/Windows CI).
Cumulative Tier 1 + 2 + 3 timing & RSS on 6 busy `01_40m` slots (8-core Apple M1, idle, `caffeinate -dims`, 0 sleep events, vs `HEAD` `83.31 s` 1T / `26.09 s` 4T / `29.48 s` live `--early` / `572 MiB` 4T RSS):
- **macOS default (Option 3A `Accelerate` AMX):**
  - `--threads 1`: `83.31 -> 23.63 s` (`13.884 -> 3.939 s/slot`, max `14.508 -> 4.182 s`, **−71.6%**), `325/325` byte-identical;
  - `--threads 0` (4 P-cores): `26.09 -> 9.69 s` (`4.349 -> 1.614 s/slot`, max `4.570 -> 1.721 s`, **−62.9%**), **4T peak RSS `572 -> 155 MiB` (−72.8%)**, `325/325` byte-identical;
  - `--threads 0 --early 141696`: `29.48 -> 11.07 s` (`4.913 -> 1.846 s/slot`, **−62.4%**; 11.8 s early pass `2.184 -> 0.802 s`, max `0.835 s`, **−63.3%**, `1.77 s` inside WSJT-X's `2.60 s` budget), `329/329` byte-identical.
- **Cross-platform ORT mode (Option 3B `screener.onnx` -> `ft8nn.onnx`, `FT8NN_BACKEND=ort` on 8-core M1):**
  - `--threads 1`: `83.31 -> 34.15 s` (`13.884 -> 5.691 s/slot`, **−59.0%**), **1T peak RSS `246 -> 187 MiB`**, `325/325` decodes;
  - `--threads 0` (4 P-cores): `26.09 -> 10.97 s` (`4.349 -> 1.828 s/slot`, **−58.0%**), **4T peak RSS `572 -> 287 MiB` (−49.8%)**, `325/325` decodes;
  - `--threads 0 --early 141696`: `29.48 -> 10.95 s` (`4.913 -> 1.825 s/slot`, **−62.9%**; 11.8 s early pass `2.184 -> 0.622 s`, max `0.689 s`, **−71.5%**), `329/329` decodes.
Validation (8-core M1, idle, `caffeinate -dims`, 0 sleep events):
- **3A (macOS default, vs `nn_v4_cpu`):** golden C == Python (`MallocScribble=1`, `--threads 4`) `00_40m` 870/870, `08_80m` 636/636, `run2/02_80m` 776/776, `run2/00_40m --stream` 988/988, AWGN 428/428 — all PASS; `tools/ci_smoke.py` 52/52 (`models/v4`) & 51/51 (`--model random`) PASS; `wsjtx/test_sidecar.sh` all 8 checks PASS; `pytest` 103 passed, 16 skipped.
- **3B (`FT8NN_SCREENER=1 FT8NN_BACKEND=ort`, tag `nn_v4_scr` vs `nn_v4_cpu`):**
  - noise (100 slots / 998): **0 false**;
  - validation run 2 (unseen, 1,077 slots): **`31,287 / 22,870 / 2`** vs `31,290 / 22,873 / 2` (**99.99%**, same 2 unconf lines `K1BMW UA0LAQ -17` + `SP6FME DO4HCR MF82`, `100.0%` confirmed);
  - validation run 1 (1,076 slots): **`37,352 / 28,465 / 1`** vs `37,363 / 28,471 / 1` (**99.97%**, same `CQ 7K7EGU/R GJ33`);
  - training recordings: **`19,881`** (jt9-only `116`, `ours / jt9 = 1.264`, `96%` corroborated) vs `19,882`;
  - AWGN: 50% **−22.55 dB** / 90% **−21.29 dB** (`0` false, identical at every SNR point);
  - golden C == Python (`MallocScribble=1`, `--threads 4`): `00_40m` 870/870, `08_80m` 636/636, `run2/02_80m` 776/776, `run2/00_40m --stream` 987/987, AWGN 428/428 — all PASS; `ci_smoke.py` 52/52 PASS.
Next: CPU efficiency roadmap (`PLAN.md` Tiers 1, 2, and 3) complete.

## Pipeline & LDPC CPU pruning (`PLAN.md` Tier 2: 2A–2E) — done 2026-11-27 (tag `nn_v4_cpu`)

Ran a 225-slot empirical probe across all 9 stations of validation run 1 (`7,650` decodes, `664,099` hypotheses on the
8-core Apple M1) to measure classical fallback, secondary fine-sync (`q = 1`), `post_pass`, and candidate-rank
distributions, then implemented Tier 2 in Python (`ft8nn/{nn_metric.py,decoder.py}`) and C (`c/src/{decode.c,ldpc.c}`):
- **2A — Gated `--also-classical` (`nsym = 1, 2, 3`) fallback:** across 225 Run-1 slots, only `14 / 7,650` decodes
  (`0.18%`) came from `nsym = 1` (`bp1`, all with NN `ee0 <= 67.45` and `cs_rat >= 5.35`) and `0` from `nsym = 2, 3`.
  Moved `symbol_spectra8` and `coherent_llr` after `k = 0` (NN) failure, gated `symbol_spectra8` on `ee0 < 69.0` (with
  `cscore >= 16.0` bypass so `tools/ci_smoke.py --model random` still passes), `nsym = 1` on `cs_rat >= 4.5`, and
  `nsym = 2, 3` on `(ee0 < 50.0 || cscore >= 16.0) && cs_rat >= 5.2` (classical CPU **`3.15 -> 0.19 s`, −94.0%**, BP
  calls **−68.7%**).
- **2B — Two-round `(q = 0, then gated q = 1)` fine-sync evaluation:** `decode_pass` now evaluates all `q = 0`
  hypotheses first, then evaluates `q >= 1` only when `q = 0` did not decode and `ee0(h0) < 72.0 || (score >= 1.70 &&
  m1 >= 0.70 * m0)`, merging in exact serial `(candidate, q)` order (eliminating all speculative `q = 1` NN + BP work on
  decoded `q = 0` candidates and pure-noise misses; Note: an aggressive `fine_sync2` `m_norm` pre-screen reached `−44.4%`
  at 1T, but cost `−0.12%` on full Run 1 via `-1.57 s` 2-Costas edge-DT and `q = 1` `osd_ch0` Chase seeds, so kept
  `fine_sync2` un-prescreened).
- **2C & 2D — `reuse_df` / `post_pass` & live `--early` audit:** verified on Run 1 that `find_candidates` already emits
  `0` stopband candidates above `3050 Hz` on 3 kHz KiwiSDR audio while ranks `500..745` yield `4.8%` of decodes; kept
  `reuse_df = 62.5 Hz` (narrowing to `50 / 42 Hz` saved only `0.10 s/slot` at 4T while losing `3` `post_pass` cascades)
  and un-capped `max_cand = 600` in early Pass 1 (capping at `300` cost `3` late-QRM decodes, while Tiers 1+2 already
  pull the 11.8 s early pass to `1.64 s` on M1 vs WSJT-X's `2.60 s` window).
- **2E — Compact check-edge tables & branchless SIMD `double` `tanh`/`atanh` (`c/src/ldpc.c`):** flattened valid
  `LDPC_NM` edges into contiguous `edge_bit[]` / `row_off[]` tables and replaced `expm1`/`log` with IEEE-754 `double`
  Cody-Waite degree-9 `expm1` (`4.58e-12` max error) and mantissa-centered `atanh` (`4.50e-13` max error), cutting
  remaining `bp/osd` CPU in half (**−79.6% vs baseline: `9.07 -> 1.85 s`**) without altering `C == Python`.
Cumulative Tier 1 + Tier 2 timing on 6 busy `01_40m` slots (8-core Apple M1, idle, no sleep events):
- `--threads 1`: `83.31 -> 60.89 s` (`13.884 -> 10.148 s/slot`, max `14.508 -> 10.779 s`, **−26.9%**, `325/325` byte-identical);
- `--threads 0` (4 P-cores): `26.09 -> 19.60 s` (`4.349 -> 3.267 s/slot`, max `4.570 -> 3.471 s`, **−24.9%**, `325/325` byte-identical);
- `--threads 0 --early 141696`: `29.48 -> 22.18 s` (`4.913 -> 3.697 s/slot`, **−24.8%**; 11.8 s early pass `2.184 -> 1.635 s`, max `1.660 s`, **−25.1%**, `0.94 s` inside WSJT-X's `2.60 s` budget, `329/329` byte-identical).
Validation (`tools/ab_run2.sh nn_v4_cpu` + `tools/validate_full.sh nn_v4_cpu`, idle 8-core M1, `WORKERS=6`, `caffeinate -dims`, no sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen, 1,077 slots): `31,290 / 22,873 / 2` vs `nn_v4_cal` `31,297 / 22,876 / 2` (**99.98%**, same 2 unconf lines `K1BMW UA0LAQ -17` + `SP6FME DO4HCR MF82`, `100.0%` confirmed);
- validation run 1 (1,076 slots): `37,363 / 28,471 / 1` vs `37,370 / 28,476 / 1` (**99.98%**, same `CQ 7K7EGU/R GJ33`);
- training recordings: `19,882` (jt9-only `117`, `ours / jt9 = 1.264`, `96%` corroborated) vs `19,884`;
- AWGN: 50% **−22.55 dB** / 90% **−21.29 dB** (`0` false, identical to `nn_v4_cal`);
- golden C == Python (`MallocScribble=1`, `--threads 4`): `00_40m` 870/870, `08_80m` 636/636, `run2/02_80m` 776/776 (and `run2/00_40m` 988/988 `--stream`), AWGN 428/428; `tools/ci_smoke.py` 52/52 (`models/v4`) and 51/51 (`--model random`); `wsjtx/test_sidecar.sh` all 8 checks PASS (159 plain, 161 live sequence); `pytest` 103 passed, 16 skipped. `tools/golden_c.py` default `--tag` updated to `nn_v4_cpu`.
Next: `PLAN.md` Tier 3 decision — remaining busy-slot CPU is ~83% ONNX Runtime (`SoftDemod`): choose between Option 3A (pure-C macOS `Accelerate` AMX backend + ORT fallback, est. `−50–55%` further CPU & `540 -> 80 MB` RSS, zero retraining) or Option 3B (cross-platform tiny ONNX screener cascade).

## Exact ONNX & C CPU cuts (`PLAN.md` Tier 1: 1A + 1B + 1C) — done 2026-11-26

Profiled `HEAD` (`models/v4` with all post-`nn_v3_f4bp` sensitivity stages) on the 8-core Apple M1 (4P + 4E, idle, no
sleep events): busy 40 m slots (`01_40m` of validation run 1, ~54 decodes/slot) took `13.88 s/slot` at 1 thread (max
`14.51 s`, `70.9%` in ONNX Runtime + `nn_features`, `11.9%` in classical fallback metrics + BP, `7.6%` in sync/baseband,
`4.8%` in subtraction) and `4.35 s/slot` wall across the 4 performance cores (`4.91 s` in live `--early 141696`, with
the 11.8 s early pass at `2.18 s` / `2.22 s` max against WSJT-X's `2.60 s` window). Wrote full CPU roadmap to `PLAN.md`
and implemented all three exact Tier-1 optimisations (`ft8nn/model.py`, `tools/export_onnx.py`, `models/v4/ft8nn.onnx`,
`c/src/{internal.h,fft.c,ft8.c,frontend.c,subtract.c,decode.c}`):
- **1A — Layer-3 sync-token pruning (`79 -> 58`) & direct fused-Attention ONNX graph:** `SoftDemod`'s final Transformer
  layer now projects `Q` and runs its residual + FFN only on the `58` `data_pos` symbols (`21` Costas sync outputs were
  discarded immediately on the next line; `−26.6%` Layer-3 Q/FFN FLOPs with unchanged `models/v4/model.pt` weights), and
  `tools/export_onnx.py` emits `com.microsoft::Attention` (layers 0–2), `com.microsoft::MultiHeadAttention` (layer 3),
  tap-wise `MatMul + BiasGelu` 1-D convs, and unfused LayerNorm (`3.48 -> 3.38 MB`, `max |onnx - torch| = 3.34e-5`,
  sign agreement `1.000000`).
- **1B — O(N) exact `sin^2` LPF & vectorised waveform synthesis:** replaced `subtract_signal`'s two `160,000`-point
  complex FFTs (`5.1 MB` allocs/decode) with the exact 3-term periodic sliding recurrence for
  `sin^2(pi k / 4000) = (1 - cos(2 pi k / 4000)) / 2` (`1.35e-16` max error vs direct FIR), vectorised `complex_wave_split`
  (`3.9e-13` max error), skipped the duplicate `d = coarse` offset in fine alignment, and used split-re/im `double`
  `block_energy` (`subtract` stage `−49.1%` at 1T, `−45.5%` in live `--early` 4T).
- **1C — Half-size real FFTs, cached plans, quickselect medians, phasor ramps, SIMD `nn_features`, & shared `post_bb`:**
  cached global `rfft_plan` (`192,000`, `3,840`), `fft_plan` (`3,200`) and Nuttall tables in `frontend_init()`; added
  `N/2` `fft_rfft`/`fft_rfft_par` and stack IFFT buffers (`n <= 4096`); replaced `qsort` medians (`124k` and `44.8k`
  doubles) with bit-identical `median_d` quickselect; replaced `28M` per-slot scalar `sin`/`cos` calls in `rotate` and
  `fractional_shift` with 64-sample re-anchored phasor steps; transposed `dft64`/`dft32` for SIMD `nn_features` and
  `symbol_spectra8`; and shared `post_bb` across `cochannel -> refine -> chase -> repeat` until a subtraction modifies `x`.
Results on 6 consecutive busy `01_40m` slots (8-core Apple M1, idle, no sleep events):
- `--threads 1`: `83.31 -> 74.23 s` (`13.884 -> 12.373 s/slot`, max `14.508 -> 12.975 s`, **−10.9%**);
- `--threads 0` (4 P-cores): `26.09 -> 22.33 s` (`4.349 -> 3.722 s/slot`, max `4.570 -> 3.890 s`, **−14.4%**);
- `--threads 0 --early 141696` (live sequence): `29.48 -> 24.83 s` (`4.913 -> 4.139 s/slot`, **−15.8%**; 11.8 s early
  pass `2.184 -> 1.882 s`, max `2.218 -> 1.907 s`, **−13.8%**, doubling margin below WSJT-X's 2.60 s deadline to `0.69 s`).
Validation (**zero decode or field changes**): `MallocScribble=1 --threads 4 --stream` before-vs-after C output
100% identical in every field on `00_40m` (`870/870`), `08_80m` (`636/636`), `01_40m` (`1,134/1,134`), and 6-slot
`1T`/`0T`/`--early` (`325/325`, `319/319`); `tools/ci_smoke.py` `52/52`; `wsjtx/test_sidecar.sh` all 8 checks PASS;
`pytest` `103 passed, 16 skipped`.
Next: `PLAN.md` Tier 2 — gated pipeline pruning (`2A` classical fallback gating, `2B` 2nd fine-sync hypothesis gating,
`2C` `post_pass` / `reuse_df` / passband `max_cand`, `2D` live early-pass budget).

## Calibrated multipath neural demodulator (`models/v4`) — done 2026-11-25 (tag `nn_v4_cal`)

Fine-tuned the exact `SoftDemod(d=128, L=4, ff=384)` architecture (`0.84M` params, **zero CPU latency cost** and no C
library changes) from `models/v3/model.pt` for 6,000 steps (`lr=2e-4`, cosine decay, `--cfg v4`, `--seed 1`, 38 min on
M1 Pro MPS) using a fresh training-only real-noise bank (`data/noise/train_bank_v4.npy`: 28,728 segments from the 1,197
training-recording slots subtracting all 19,817 `nn_v3_opt8` decodes, `real_noise_p=0.5`).
Training recipe findings (`ft8nn/synth_bb.py`, `train.py`, `tests/test_synth_bb.py`):
- **Rejected intermediate (`runs/v4_ft`):** adding `costas_att_p=0.15` (3–20 dB Costas attenuation) gained `+225` on
  run 1 (`+158` slot) and `+100` on run 2 (`+46` slot), but failed the run-2 gate (`unconf` `1 → 4`): attenuating Costas
  taught the net to trust non-Costas tones, more than doubling `<20` `exp_err` hallucinations on wrong-Costas 8-FSK
  signals (`168 → 353 / 1024`, `min 1.18 → 0.37`).
- **Shipped (`models/v4` = `runs/v4_cal`):** `v4_cfg()` keeps `costas_att_p=0.0`, adds 2-ray Watterson frequency-selective
  multipath fading (`multipath_p=0.25`, delay `0.5–3.0 ms`), slightly wider off-grid tolerance (`df_wide_p=0.08`,
  `df_wide=0.8 Hz`), and calibrated negative rows (`neg_p=0.05`, target `bits=0.5` → `LLR=0`) covering pure/real noise,
  wide off-time FT8 ghosts up to `±3.0 s`, off-frequency ghosts, and wrong-Costas 8-FSK signals (`neg_wrong_costas_p=0.25`).
  Calibration tail stress tests (`exp_err`, higher = safer, OSD gate ~35–42):
  - real receiver noise (2,048 segs, `mean / p01 / min`): `v3` `72.3 / 61.8 / 50.0` → **`v4` `82.6 / 69.3 / 54.3`**;
  - strong off-freq FT8 ghosts (1,024 segs, `mean / min / <42`): `v3` `68.2 / 32.0 / 1` → **`v4` `75.9 / 49.8 / 0`**;
  - strong wrong-Costas 8-FSK (1,024 segs, `mean / min / <42`): `v3` `56.9 / 4.7 / 58` → **`v4` `82.4 / 64.2 / 0`**.
Exported `models/v4/ft8nn.onnx` (`3.48 MB`, `max |onnx - torch| = 2.57e-05`, sign agreement `1.000000`) and updated
defaults in `tools/{ab_run2.sh,validate_full.sh,golden_c.py,ci_smoke.py}`, `tests/{test_onnx.py,test_search_range.py}`,
`wsjtx/{ft8nn_sidecar.cpp,test_sidecar.sh}` (with `models/v3` fallback), and `CLAUDE.md` (`models/v3` kept on disk).
Results vs `nn_v3_opt8` (M1 Pro, 8 workers):
- noise (100 slots / 998): **0 false**;
- validation run 1 (1,076 slots): 37,114 / 28,322 / 1 → **37,370 / 28,476 / 1** (**+256 / +154 slot-confirmed**, all
  9/9 stations up, `CQ 7K7EGU/R GJ33` `osd_ap00`);
- validation run 2 (unseen, 1,077 slots): 31,216 / 22,851 / 1 → **31,297 / 22,876 / 2** (**+81 / +25 slot-confirmed**,
  `0` CQ hallucinations; 1 of the 2 unconf is real DX `K1BMW UA0LAQ -17` `osd_ch0` whose sender `UA0LAQ` was spotted on
  15 m 13 min later outside the ±5 min window, leaving 1 actual false `SP6FME DO4HCR MF82` `osd0`);
- validation run 3 (unseen, 1,447 slots): 29,760 / 22,368 / 1 → **29,872 / 22,437 / 0** (**+112 / +69 slot-confirmed**,
  **0 unconfirmed** vs `<...> C29IUP +35`);
- **pooled unseen runs 2 + 3 (2,524 slots):** 60,976 / 45,219 / 2 → **61,169 / 45,313 / 2** (**+193 / +94 slot-confirmed**,
  actual false `2 → 1`); **pooled runs 1–3 (3,600 slots):** 98,090 / 73,541 / 3 → **98,539 / 73,789 / 3** (**+449 / +248**);
- training recordings (note: noise in `train_bank_v4.npy`): 19,817 (jt9-only 119) → **19,884 (jt9-only 116)**
  (`ours/jt9 = 1.264`);
- AWGN: 50% −22.55 → **−22.55 dB** / 90% −21.30 → **−21.29 dB** (`0` false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 870/870, 08_80m 636/636, run-2 02_80m 776/776 (and
  run-2 00_40m 988/988 `--stream`), AWGN 428/428; `tools/ci_smoke.py` 52/52; `wsjtx/test_sidecar.sh` all checks (159
  decodes, live sequence 161); `pytest` 112/112. `tools/golden_c.py` default `--tag` updated to `nn_v4_cal`.
- **Cumulative gain across all 8 roadmap options (`nn_v3_f4bp` → `nn_v4_cal`):**
  - Unseen run 2: `29,743 / 21,858 / 1` → **`31,297 / 22,876 / 2`** (**`+1,554 (+5.2%)` / `+1,018` slot-confirmed**, actual false `1 → 1`);
  - Validation run 1: `34,765 / 26,638 / 1` → **`37,370 / 28,476 / 1`** (**`+2,605 (+7.5%)` / `+1,838` slot-confirmed**);
  - Training recordings: `18,724 (jt9-only 195)` → **`19,884 (jt9-only 116)`** (**`+1,160`, `−79` jt9-only**, `ours/jt9 = 1.264`);
  - AWGN: `−22.49 / −21.24 dB` → **`−22.55 / −21.29 dB`** (`0` false); noise `0/998` false.

## Micro-shift 3×3 TTA refinement on failed low-error hypotheses — done 2026-11-25 (tag `nn_v3_opt8`)

Weak or fading signals whose Costas `fine_sync2` lands ~`0.4 Hz` or `5 ms` off-centre fail single-slot decoding
despite low NN expected bit errors (`exp_err < 45`, ~4–6 failed non-early hypotheses per busy slot, `0` on pure
noise). Running a 3×3 micro-shift probe on validation run 1 found that picking the single cleanest neighbour beats
LLR averaging (`+37` vs `+22` on 3 busy stations) and yields `+81` strict new decodes (`58` slot, `20` active, `0`
unconf, `3` n/a = `100.0%` confirmed) across all 9 run-1 stations at ~1% extra NN calls.
Changes (`ft8nn/decoder.py`, `bench/run_real.py`, `c/include/ft8nn.h`, `c/src/decode.c`, `c/tools/ft8nn_cli.c`,
`tests/test_refine.py`):
- `_refine_stage` / `refine_stage` (`REFINE = (45.0, 1.0, 0.4, 1, 64)`, methods `bp_rf` / `osd_rf` / `osd_bp_rf`, C
  `FT8NN_BP_RF` / `FT8NN_OSD_RF` / `FT8NN_OSD_BP_RF`): runs after `_cochannel_stage` and before `_chase_stage`
  (disabled on early passes) on up to `64` deduplicated (`1.5 Hz / 0.04 s`) failed non-early hypotheses with
  `exp_err < 45.0`; evaluates the 8 surrounding `±0.4 Hz × ±1 sample` offsets in one NN batch; if the lowest-`exp_err`
  neighbour improves `exp_err` by `≥ 1.0`, decodes it with BP → OSD-2 → `osd_bp`, plausibility, and `_is_ghost`.
  Accepted decodes are subtracted and fed into `post_pass` and future context.
Results vs `nn_v3_opt6` (`tools/ab_run2.sh nn_v3_opt8` + `tools/validate_full.sh nn_v3_opt8`, M1 Pro, 8 workers, no
sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen): 31,133 / 22,794 / 1 → **31,216 / 22,851 / 1** (**+83 / +57 slot-confirmed**, `+84 / −1`,
  same `CQ CR4UVW PI49`);
- validation run 1: 36,996 / 28,236 / 1 → **37,114 / 28,322 / 1** (**+118 / +86 slot-confirmed**, same
  `CQ KR9ZUC/R AO63`);
- training recordings: 19,768 (jt9-only 127) → **19,817 (jt9-only 119)** (**+49, −8 jt9-only**, `ours/jt9 = 1.260`);
- AWGN: 50% −22.50 → **−22.55 dB** / 90% −21.28 → **−21.30 dB** (`0` false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 866/866, 08_80m 639/639, run-2 02_80m 773/773 (and
  run-2 00_40m 986/986 `--stream`), AWGN 430/430; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 111/111. `tools/golden_c.py` default `--tag` updated to `nn_v3_opt8`.
Next: Option 7 — next-generation neural demodulator (`models/v4`).

## Context & repeat-stage extensions: 3-minute memory, clear-winning successors, and `i3=4` — done 2026-11-25 (tag `nn_v3_opt6`)

Three orthogonal extensions to context a-priori (`_try_ctx` / `try_ctx`) and the repeat stage (`_repeat_stage` /
`repeat_stage`), all tuned on validation run 1 with wrong-band shuffle nulls, PSKReporter verification, and `jt9`
exact-text stale checks (`ft8nn/decoder.py`, `bench/run_real.py`, `c/src/decode.c`, `tests/test_repeat.py`):
1. **3-minute station memory (`CTX_AGES = (30, 60, 90, 120, 150, 180)`, C `CTX_HIST = 12`):** extends context lookback
   from 2 same-parity periods (`30/60 s`) to 6 (`30..180 s`, keeping Chase combining at `30/60 s`), with `CTX_MAX_HARD = 52`
   on `osd_cx` (eliminates the sole `nhard=57` wrong-band null hit `R8PG GB1RBL R IQ98` while keeping >98% of real
   `osd_cx` decodes). `_repeat_stage` caps per-sender locations to the 2 newest distinct `(f0, dt)` positions (`≥1 Hz`
   or `≥0.05 s` apart) so 6-slot history stays fast.
2. **Clear-winning successors in `_repeat_stage` (`REPEAT_SUCC = (0.55, 0.20)`):** accepts `k1 not in prior` when a
   sendable successor beats all ~130 competitors with `rho >= 0.55` and `margin >= 0.20` (zero extra NN calls; run-1
   probe: `+220` new decodes, `0` unconf, `42/42` `jt9` exact match, `0 / 140,539` wrong-band null).
3. **`i3=4` non-standard calls in context AP and `_repeat_stage`:** adds `i4_pair` (74 pinned bits, QSO only) and
   `i4_call` (61 pinned bits) to `context_patterns`, extends `_sender_key` / `same_sender` to `i3=4` (`c58` when
   `icq=1` or `iflip=0`, `(h12, c58)` otherwise), and adds `i3=4` groups to `_repeat_stage` with runner-up floored at
   `REPEAT_SOLO = 0.35` (`0 / 4,101` wrong-band null, `7/7` `jt9` exact match).
Results vs `nn_v3_opt5b` (`tools/ab_run2.sh nn_v3_opt6` + `tools/validate_full.sh nn_v3_opt6`, M1 Pro, 8 workers, no
sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen): 30,454 / 22,373 / 1 → **31,133 / 22,794 / 1** (**+679 / +421 slot-confirmed**, same
  `CQ CR4UVW PI49`; `rp_stale` vs `jt9`: **205 / 205 exact match, 0 stale**);
- validation run 1: 35,850 / 27,450 / 1 → **36,996 / 28,236 / 1** (**+1,146 / +786 slot-confirmed**, same
  `CQ KR9ZUC/R AO63`; `rp_stale` vs `jt9`: **335 / 335 exact match, 0 stale**);
- training recordings: 19,286 (jt9-only 161) → **19,768 (jt9-only 127)** (**+482, −34 jt9-only**, `ours/jt9 = 1.257`);
- AWGN: 50% −22.50 / 90% −21.28 dB (identical, `0` false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 865/865, 08_80m 639/639, run-2 02_80m 769/769 (and
  run-2 00_40m 986/986 `--stream`), AWGN 429/429; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 110/110. `tools/golden_c.py` default `--tag` updated to `nn_v3_opt6`.
Next: Option 7 (next-generation neural demodulator `models/v4`) or Option 8 (fallback LLR ensembling / test-time
augmentation on failed `E < 48` hypotheses).

## Fallback OSD-3 in verified stages and wider BP-only burst erasure — done 2026-11-24 (tag `nn_v3_opt5b`)

Offline probing of all 6,056 strict-failed run-1 residual neural hypotheses (`exp_err < 45`) found:
- Damped (`beta=0.5`), layered (serial check-node), clipped (`±3`/`±4`), scaled (`0.5×`), and 60-iter BP added **0**
  decodes beyond existing `bp + osd-2 + osd_bp`.
- Global `argmin` OSD-3 (`k2=60, k3=28`) on all OSD stages (`nn_v3_opt5`) gained `+94` (`+60` slot) on unseen run 2
  with `0` noise false decodes, but **failed** the run-2 gate: unpinned `osd0` admitted `1` new unconfirmed decode
  (`HY3TBG 5V5SMW CQ25` at `dt=2.30 s`) and displaced `39` real order-2 decodes. Rejected.
- Keeping unpinned stages (`osd`, `osd_bp`, `osd_ap`, `osd_cc`) at `order=2 (k2=40)` and applying strict fallback
  `order=3 (k2=60, k3=28)` (with exact pivot-reliability lower-bound pruning `p_rel_sum < bd + 1e-12`, bit-identical
  to exhaustive evaluation) ONLY after `order=2` fails inside the two multi-constraint verified stages (`_try_ctx`
  with 32–61 pinned bits + CRC-14, and `_chase_stage` with 2-slot `rho_t/rho_p/margin_t` verification), plus raising
  **BP-only** burst erasure to `erase_bp_gate=30.0` (while keeping wide-window `osd_er` strictly at `15.0`; `0 / 5,000`
  false on worst-case `exp_err ~ 33` noise, `0` false on run-1 wrong-band context & cross-band Chase nulls):
Changes (`ft8nn/ldpc.py`, `ft8nn/decoder.py`, `c/src/ldpc.c`, `c/src/decode.c`, `tests/test_ldpc.py`):
- `osd_decode(llr, order=3)`: adds `k2=60` pairs and `k3=28` triples with exact lower-bound pruning (`order=2` keeps
  `k2=40`).
- `_try_ctx` / `try_ctx` and `_chase_stage` / `chase_stage`: try `order=2` first, fall back to `order=3` on failure.
- `_decode_pass` / `decode_hyp`: run BP-only burst erasure (`bp_er`) for `exp_err < 30.0`; wide-window `osd_er` stays
  gated at `exp_err < 15.0`.
Results vs `nn_v3_chase` (`tools/ab_run2.sh nn_v3_opt5b` + `tools/validate_full.sh nn_v3_opt5b`, M1 Pro, 8 workers,
no sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen): 30,380 / 22,326 / 1 → **30,454 / 22,373 / 1** (**+74 / +47 slot-confirmed**, same
  `CQ CR4UVW PI49`);
- validation run 1: 35,729 / 27,372 / 1 → **35,850 / 27,450 / 1** (**+121 / +78 slot-confirmed**, same
  `CQ KR9ZUC/R AO63`);
- training recordings: 19,228 (jt9-only 164) → **19,286 (jt9-only 161)** (**+58, −3 jt9-only**);
- AWGN: 50% −22.49 → **−22.50 dB** / 90% −21.24 → **−21.28 dB** (`0` false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 854/854, 08_80m 634/634, run-2 02_80m 760/760 (and
  run-2 00_40m 961/961 `--stream`), AWGN 429/429; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 108/108. `tools/golden_c.py` default `--tag` updated to `nn_v3_opt5b`.
Next: Option 6 — context & repeat-stage extensions (clear-winning successors in `_repeat_stage`, longer station
memory 90–300 s, `i3=4` non-standard calls in context/repeat).

## Cross-slot soft LLR Chase combining — done 2026-11-24 (tag `nn_v3_chase`)

Weak stations repeating the same transmission 30 or 60 s apart (same parity) frequently fail single-slot BP/OSD in
both slots even though their neural soft LLRs carry strong correlated bit evidence (`exp_err < 68` vs noise ~70).
Because `reuse_df` skips unchanged candidates in later passes, caching each failed non-early candidate's last NN LLR
vector (`float32[174]`, capped at `256` lowest-`exp_err` entries per slot after filtering within `3 Hz / 0.05 s` of
any decoded signal) costs **zero extra NN calls**.
Changes (`ft8nn/decoder.py`, `bench/run_real.py`, `c/include/ft8nn.h`, `c/src/decode.c`, `c/tools/ft8nn_cli.c`,
`tests/test_chase.py`):
- `_chase_stage` / `chase_stage` (methods `bp_ch` / `osd_ch`, C `FT8NN_BP_CHASE` / `FT8NN_OSD_CHASE`) runs after
  `_cochannel_stage` and before `_repeat_stage`, matching failed hypotheses across `t-30` and `t-60` within
  `±2.5 Hz × ±0.12 s`, combining clipped LLRs (`±4.0`) for 2-slot and 3-slot pairs/triples, and decoding with BP +
  gated OSD-2 + `_plausible` + `_is_ghost`.
- Stale-message & noise guard (tuned on validation run 1: 433 strict new decodes = 335 slot-confirmed, 92 active, 0
  unconfirmed; 0 false on 8× cross-band shuffle null of 106k pairs; 0 `jt9` disagreements): rejects any sender already
  decoded in slot `t`, requires uncombined slot agreement `rho_t >= 0.30` and `rho_p >= 0.20` (clipped `±2.0`), and
  requires the combined codeword to beat all sendable `_successors(b77)` on slot `t`'s own LLRs by `margin_t >= 0.05`
  (or beat `REPEAT_SOLO = 0.35`, i.e. `rho_t >= 0.40`, for CQs and non-standard messages).
- Accepted Chase decodes are subtracted and fed into `post_pass` and future `t+30`/`t+60` `context`, unlocking
  substantial downstream `rp` and `bp_cx`/`osd_cx` decodes as well.
Results vs `nn_v3_opt3` (`tools/ab_run2.sh nn_v3_chase` + `tools/validate_full.sh nn_v3_chase`, M1 Pro, 8 workers, no
sleep events):
- noise (100 slots / 998): **0 false** (plus 0 false on a 30-slot continuous noise chain);
- validation run 2 (unseen): 29,910 / 21,975 / 1 → **30,380 / 22,326 / 1** (**+470 / +351 slot-confirmed**, same
  `CQ CR4UVW PI49`; 8/8 `jt9` same-sender overlap exact match, 0 stale);
- validation run 1: 35,104 / 26,879 / 1 → **35,729 / 27,372 / 1** (**+625 / +493 slot-confirmed**, same
  `CQ KR9ZUC/R AO63`);
- training recordings: 18,782 (jt9-only 183) → **19,228 (jt9-only 164)** (**+446, −19 jt9-only**);
- AWGN: 50% −22.49 / 90% −21.24 dB (identical, 0 false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 851/851, 08_80m 634/634, run-2 02_80m 759/759 (and
  run-2 00_40m 958/958 `--stream`), AWGN 429/429; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 107/107. `tools/golden_c.py` default `--tag` updated to `nn_v3_chase`.
Next: Option 5 — stronger single-slot LDPC / OSD (`argmin` OSD-3 / wider `k2`, damped/scaled BP on trapping sets,
spike-targeted erasure).

## Bandwidth-scaled `max_cand` and post-`cc`/`rp` targeted pass — done 2026-11-24 (tag `nn_v3_opt3`)

A residual probe on validation run 1 (subtracting all `nn_v3_ccpara` decodes and running one pass with `max_cand=1500`)
found 59 extra real decodes (43 slot-confirmed, 0 unconfirmed) truncated between candidate ranks 600–900 (675 of 1,077
run-1 slots hit `max_cand=600` after the 4 kHz search widening, and 0 decoded past rank 900), plus 102 decodes within
62.5 Hz of subtracted `_cochannel_stage` (`cc`) or `_repeat_stage` (`rp`) decodes (`rp` decodes were never subtracted
and no pass ran after `cc`/`rp`).
Changes (`ft8nn/decoder.py`, `bench/run_real.py`, `c/src/decode.c`):
1. `_scaled_max_cand` / `scaled_max_cand`: scales `max_cand` linearly with searched width (`600` for ≤2.57 kHz, `900`
   at default 150–4000 Hz, `1101` at 200–4910 Hz, capped at `1200`). Early pass (`ft8nn_decode_early` /
   `_decode_early_final`) keeps `600` so live WSJT-X 11.8 s latency is unchanged.
2. `post_pass`: accepted `rp` decodes are now subtracted too, and when `cc` or `rp` adds any decode, one targeted
   pass runs on candidates within `62.5 Hz` (`reuse_df`) of those `cc`/`rp` frequencies (zero extra work on slots where
   `cc`/`rp` add nothing, including noise/AWGN).
Results vs `nn_v3_ccpara` (`tools/ab_run2.sh nn_v3_opt3` + `tools/validate_full.sh nn_v3_opt3`, M1 Pro, 8 workers, no
sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen): 29,750 / 21,860 / 1 → **29,910 / 21,975 / 1** (+160 / +115 slot-confirmed, same `CQ CR4UVW PI49`);
- validation run 1: 34,789 / 26,652 / 1 → **35,104 / 26,879 / 1** (+315 / +227 slot-confirmed, same `CQ KR9ZUC/R AO63`);
- training recordings: 18,733 (jt9-only 193) → **18,782 (jt9-only 183)** (+49, −10 jt9-only);
- AWGN: 50% −22.49 / 90% −21.24 dB (identical, 0 false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 828/828, 08_80m 631/631, run-2 02_80m 756/756 (and
  run-2 00_40m 950/950 `--stream`), AWGN 429/429; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 103/103. `tools/golden_c.py` default `--tag` updated to `nn_v3_opt3`.
Next: Option 4 — cross-slot soft LLR Chase combining across consecutive same-parity slots.

## Co-channel parabolic centring — done 2026-11-24 (tag `nn_v3_ccpara`)

In `_cochannel_stage` (`ft8nn/decoder.py`, C `cc_search` in `c/src/decode.c`), each local maximum of `data_sync`
(step 0.5 Hz × 2 baseband samples) was used raw as the centre of the 3×3 NN refinement (`±0.4 Hz × ±1 sample`).
`data_sync`'s 32-sample window peaks ~1 sample late relative to symbol-aligned NN features (run 1 `01_40m` + `02_40m`
neighbour decodes skewed 38 at `b = −1` vs 10 at `b = +1`, centre hit rate 67.7%). Now each peak uses the same
3-point log-parabolic sub-grid interpolation as `fine_sync2` in frequency (`df0 = dfs[i] + _parabolic(M[:, j], i) * 0.5`)
and time (`s0 = start0 + round(dts[j] + _parabolic(M[i, :], j) * 2 - 1.0)`), with zero extra FFTs: centre hits rise
to 77.1% and `−1/+1` balance to 16 vs 14.
Results vs `nn_v3_f4bp` (`tools/ab_run2.sh nn_v3_ccpara` + `tools/validate_full.sh nn_v3_ccpara`, M1 Pro, 8 workers,
no sleep events):
- noise (100 slots / 998): **0 false**;
- validation run 2 (unseen): 29,743 / 21,858 / 1 → **29,750 / 21,860 / 1** (+7 / +2 slot-confirmed, same `CQ CR4UVW PI49`);
- validation run 1: 34,765 / 26,638 / 1 → **34,789 / 26,652 / 1** (+24 / +14 slot-confirmed, same `CQ KR9ZUC/R AO63`);
- training recordings: 18,724 (jt9-only 195) → **18,733 (jt9-only 193)** (+9, −2 jt9-only);
- AWGN: 50% −22.49 / 90% −21.24 dB (identical, 0 false);
- golden C == Python (`MallocScribble`, `--threads 4`): 00_40m 821/821, 08_80m 629/629, run-2 02_80m 753/753 (and
  run-2 00_40m 937/937 `--stream`), AWGN 429/429; `tools/ci_smoke.py` 51/51; `wsjtx/test_sidecar.sh` all checks;
  `pytest` 103/103. `tools/golden_c.py` default `--tag` updated to `nn_v3_ccpara`.
Also tried and rejected on run 1 (never touched run 2):
- **Clean-first pass 0** (`cp0_bp4` 34,714 / 26,610 / 0; `cp0_bp5` 34,720 / 26,612 / 0; `cp0_cons4` 34,740 / 26,615 / 0
  vs 34,765 / 26,638 / 1): deferring deep stages out of pass 0 eliminates run 1's false decode (`1 → 0`) but loses
  23–28 slot-confirmed decodes because pass-0 subtraction perturbs `find_candidates`'s 1-D peak-picker on ~12 weak
  pass-0 signals (and their context chains).
- **Costas-safe subtraction** (masking Costas arrays in `subtract.py` and extrapolating `a(t)` from data symbols):
  rescued 15/15 vs 12/15 synthetic AWGN co-channel pairs, but on 12 real fading 40 m slots (`02_40m`) dropped decodes
  616 → 469 (−147; pass-0 residual RMS 0.28 → 0.46) because 1.12 s phase extrapolation fails under real HF fading.
Next: Option 3 — diagnose the 106 residual-OK budget/order misses and fix wideband `max_cand` candidate starvation.

## Live comparison: remote decodes from the skimmer add-on where there is one — done 2026-11-16

The remote column used to come from UberSDR's spot feed (`/ws/dxcluster`, `subscribe_digital_spots`), which sends each
station once every few minutes: on 40 m at an instance with the add-on it carried ~5 decodes a slot where its decoder had
~21 (8 slots: 111 of 126 dropped decodes were stations already spotted). Our extra decodes then looked like remote misses.
`tools/live_compare.py` now checks `/addon/skimmer/` first and, when the add-on is there, reads its event stream
(`/addon/skimmer/api/events`, event `ft`: every decode of each slot, one event a dial a slot), else falls back to the
spot feed with the column titled "REMOTE SPOTS (repeats dropped)". Directory survey 2026-11-16: 3 of 76 public
instances have the add-on (WESSEX, K1RA, K1HTV-4; all stream FT8 on 160–10 m).
Validation: 44 focused tests passed; live, 55 s each: an instance via the add-on 21–24 remote decodes a slot,
oe3gbb-1 via spots 5–11.
Next (fairness): OpenWebRX also sends every decode (`secondary_demod`; checked live 2026-11-16, stations repeat every
30 s; 108 Receiverbook receivers decode FT8 on 40 m), so the fair remote sources are OpenWebRX and add-on instances.
Lossless UberSDR audio — done 2026-11-16: the client asks for `format=pcm-zstd` (each message one zstd frame of a
little-endian header and big-endian int16 samples; ka9q_ubersdr `pcm_binary.go`), decompressed by the system libzstd
through ctypes (nothing built); no libzstd or a refused upgrade falls back to Opus, and the status line names the
audio. Live, two sessions on one add-on instance, 5 slots of 40 m: our decoder 219 decodes on lossless vs 203 on
Opus (20 only lossless, 4 only Opus); remote decodes we lacked 22 vs 38. 47 focused tests passed; curses UI not run.
Picker limited to fair sources — done 2026-11-16: it lists UberSDR instances with the skimmer add-on (from the
directory's `addons`) and OpenWebRX receivers probed live at startup (Receiverbook map, then each `metrics.json` for
an FT8 decoder on a band; ~16 s for 433), add-on instances first, OpenWebRX by FT8 decode count; `--include-spots`
adds the spots-only UberSDR instances, `--no-openwebrx` skips Receiverbook. Live: 701 entries (666 OpenWebRX, 35
add-on), on 40 m 106 OpenWebRX and 3 add-on. OpenWebRX's status line names its audio (ADPCM is the operator's
choice, decided after connecting). `parse_receiverbook`/`ft8_decode_counts` moved into `tools/live_compare.py`
(the directory builder imports them). 50 focused tests passed; curses UI not run.
Next: the OpenWebRX client picked a "1090MHz ADSB" profile on one 40 m receiver (0 decodes); ADPCM vs PCM effect on
our decodes is unmeasured.

## Live comparison against one chosen UberSDR instance — done 2026-11-16

`tools/live_compare.py --instance ADDRESS` (IP, host:port or URL; bare means `http://`, `https://` on :443) skips the
public directory and benchmarks against that one instance, private/LAN ones included. Bands come from the instance's
own `/api/description` tuning range (404 → UberSDR's 10 kHz–30 MHz); digital decoding off → refused; the header
shows `Instance: <url>`. Validation: 40 focused tests passed (`tests/test_live_compare.py`, `tests/test_receiverbook_directory.py`); address parsing and band lists checked against a live
public instance; an unresolvable host fails before the picker. Full audio/decoder UI not exercised for this change.

## ONNX supply-chain audit; ONNX Runtime telemetry off — done 2026-11-22

The user heard ONNX was compromised. **What is known (as of 2026-11-20):** PyPI `agent-framework` 1.26.1/1.26.2
(Microsoft) carried a credential stealer (a `.pth` start-up hook), live ~55 min on 2026-11-17 from 20:35 UTC; Wiz says
a Microsoft release-signing (ESRP) certificate was stolen. Microsoft made `microsoft/onnxruntime` and ~7 related repos
private "while we investigate" (still 404 on 2026-11-22). No source names a tampered onnx/onnxruntime release.
**Audit of the M1 (not yet the M4):** no `agent-framework` or its payload files anywhere; every start-up `.pth` is
standard. onnx 1.23.2, onnxruntime 1.31.1, onnxscript 0.7.2, onnx-ir 1.1.0: all 1,774 installed files match their
wheels' RECORD, and the `uv.lock` hashes equal PyPI's (uploaded 2026-09-09..10-26, before the incident).
`third_party/onnxruntime-osx-arm64-1.31.1` (downloaded 2026-11-09): its code and data bytes equal the
Developer-ID-signed dylib in NuGet `Microsoft.ML.OnnxRuntime` 1.31.1 (published 2026-10-28); only the signature differs.
**Found instead: ONNX Runtime 1.31.1 sends telemetry to Microsoft** (1DS, `mobile.events.data.microsoft.com`): a device
ID, hardware model, OS, program name and errors, queued in `~/Library/Application Support/Microsoft/DeveloperTools/
.onnxruntime/onnxruntime.db`. `ft8nn_cli`, `ft8nn_sidecar`, `jt9nn`, `jt9nn-small` and Python had each sent at least
once (macOS URL caches, 2026-11-09..13). **Change:** `ft8nn_open` sets `ORT_DISABLE_TELEMETRY=1` (a user's own value wins)
before `CreateEnv` and calls `DisableTelemetryEvents`; `tools/export_onnx.py` and `tests/test_onnx.py` set it before
importing onnxruntime. `tools/get_onnxruntime.sh` (NuGet since 2026-11-19, section below; its package pin
`6871ccbc…` equals an independent download here) now also checks a reused osx-arm64 1.31.1 folder's library:
the NuGet build `2685dc29…` or the GitHub release's `17500d6b…`, anything else exits 1.
**Tests:** sandboxed (outbound network denied, `HOME` in a scratch folder): the CLI, the sidecar and `test_onnx.py`
write no telemetry; plain onnxruntime without the opt-out writes 4 files (the control). HEAD vs new C, run 4
`07_20m`: 120 slots 4,578 decode lines and `--stream --early 141120` 40 slots 1,395 lines, byte-identical.
`wsjtx/test_sidecar.sh` passes. `golden_c.py` not run (its `nn_v3_snr` references are on the M4). Queued events and
ORT's device ID deleted on the M1.
**Next:** do not upgrade ONNX packages or ONNX Runtime (e.g. onnxruntime 1.32.0) until Microsoft explains;
`uv sync` is safe (hashes pinned). On the M4: same audit, and clear its `.onnxruntime` telemetry folder.

## ONNX Runtime from NuGet — done 2026-11-19 (CI was failing)

**github.com/microsoft/onnxruntime is gone** (404 since about 2026-11-18, release downloads included; Microsoft has
said nothing, onnxruntime.ai still links there), so `tools/get_onnxruntime.sh` failed in both CI workflows (windows
run 44495816140: `curl: (22) ... 404`). It now downloads Microsoft's NuGet package `Microsoft.ML.OnnxRuntime`
(one 152 MB zip with every platform's library), checks it against a pinned SHA-256 (1.31.1:
`6871ccbc…2e7c679a`; another version needs `ORT_SHA256=`), and unpacks this platform's headers and library into the
same `third_party/onnxruntime-<plat>-<ver>/{include,lib}` layout as before (plus the `libonnxruntime.1.dylib` /
`libonnxruntime.so.1` names the library records for itself). **Same build:** the NuGet osx-arm64 library has all 31
Mach-O sections byte-identical to the GitHub release's (23 MB of code); only Microsoft's code signature replaces the
ad-hoc one; headers identical but for CRLF line ends. Checked in a fresh worktree on the mini: golden C == Python 4/4
with every field equal against `nn_v3_snr` (00_40m 815, 08_80m 629, run-2 02_80m 754, AWGN 429), pytest 97 passed;
a wrong hash exits 1 and unpacks nothing. The NuGet package has no macOS x86_64 library (the GitHub releases had),
so Intel Macs are no longer supported by the script. Existing `third_party/onnxruntime-*-1.31.1` folders are reused.

## SNR reports in line with jt9 — done 2026-11-16 (tag `nn_v3_snr`)

The user asked why our SNR did not match jt9's. **Before:** on runs 2–4 pooled (80,743 decodes both made) ours − jt9
had a median of −3.9 dB and a slope of 0.75 (ours vs jt9). The gap depended on audio frequency (median −27.4 dB at
3000 Hz, −20.9 at 2750, −8 at 500, +1.4 at 1500) and on the receiver (−0.1 to −6.6 dB).
**Why:** both compute SNR = 10·log10(power on the decoded tones / noise per bin − 1) − constant. They differ in the
noise. jt9 (`lib/ft8/get_spectrum_baseline.f90`, `baseline.f90`) takes the noise *at the signal's frequency*: the
slot's average spectrum (3840-point Nuttall windows, 3.125 Hz bins) in dB over [nfa, nfb]; in each of 10 segments the
points at or below the 10th percentile; a degree-4 polynomial through them, + 0.65 dB. We took *one number per slot*,
the median power over 200–3000 Hz (`Baseband.noise_psd`). That was wrong three ways:
- (1) KiwiSDR audio falls off towards 3 kHz and below ~1 kHz, so at the edges the real floor is far below the median.
- (2) On a busy band the median takes in signal energy, so everything read low there. On a quiet band the empty
  edges pull the median below the mid-band floor, so mid-band SNRs read high.
- (3) The median was recomputed on each pass's residual. Strong signals, decoded first, read low; weak ones, decoded
  later, read high. That is the 0.75 slope.

**Change:** `frontend.spectrum_baseline` is a port of jt9's floor, and `Baseband.noise_ratio(f0)` turns it into the
units `downsample` normalises to; `decoder.estimate_snr(h, bits77, bb)` uses it. In C: `spectrum_baseline` /
`baseband_noise_ratio` in `c/src/frontend.c`, and `sync_hyp.nratio`, set by `fine_sync2` and the co-channel stage.
Only the SNR uses it. The network's input scale (`noise_psd`) is unchanged, so decodes are byte-identical. Two
details are needed to match jt9 3.0.x, besides the port:
- **Fit range = jt9's [nfa, nfb]:** WSJT-X's request range when there is one (`decode_slot(snr_rng=)`,
  `run_real.py --range`, C `ft8nn_set_range`), else jt9's command-line default 200–4000 Hz (`BASE_NFA/BASE_NFB`).
  Our 150 Hz search floor reads +11 dB vs jt9 below 500 Hz: 150–200 Hz is as empty as 3–4 kHz on these
  recordings and pulls the fit down.
- **The floor sees the first 11.8 s in a 15 s buffer, the rest zero** (`BASE_CUT` = 41·3456 samples). jt9 decodes
  a file the way WSJT-X decodes live, at 11.8 / 13.5 / 14.4 s with the buffer zeroed past that point
  (`lib/jt9.f90` nzhsym 41/47/50, read in the WSJT-X 3.0.1 source; the installed 3.0.2 jt9 reproduces the run-1
  labels exactly). The cut is a step in the waveform. Its splatter fills the empty 3–4 kHz, which lifts jt9's fit at
  the top edge by up to ~15 dB and lowers it mid-band by 2–4 dB. On 149 clean signals added to real run-1 slots, the
  full slot left ours − jt9 at −2.4..+8.2 dB per 500 Hz; the cut left a flat +1.1. The scale counts only the window
  energy on audio, which removes that +1.1. Our early pass ends at the same sample, so both passes see one floor.

`SNR_OFFSET` 0.23 → −0.32: re-fitted on synthetic AWGN (`tools/calib_snr.py`, +0.55 dB at −20/−18/−16). jt9 reads the
true SNR there too. The WSJT-X sidecar now clamps at −25 dB as jt9 3.0 does (`ft8b.f90`; master and 2.x: −24); the
CLI and decode files keep the unclamped value.
**Note: matching jt9 copies its distortion.** On noise through a KiwiSDR-like passband, jt9 itself reads +12..+15 dB
at the edges and −5 mid-band vs the true SNR, and so do we now. On flat noise both read the truth (±0.4 dB).
**Results** (`tools/cmp_snr_jt9.py`, new; medians of ours − jt9, `nn_v3_f4bp` → `nn_v3_snr`):

| | decodes shared | all | slope | per jt9-SNR bin | per 250 Hz bin | per receiver |
|---|---|---|---|---|---|---|
| run 1 | 26,356 | −6.0 → **+0.2** | 0.89 → **0.98** | → −0.1..+0.4 | −27.1..−1.9 → **0.0..+0.3** | → 0.0..+0.3 |
| runs 2–4 pooled | 80,743 | −3.9 → **+0.1** | 0.75 → **0.99** | −10.8..+1.9 → **0.0..+0.2** | −27.4..+1.4 → **−0.1..+0.4** | → −0.2..+0.3 (36) |

Synthetic slots (`jt9` 3.0.2 on the same WAVs): flat noise and a KiwiSDR-like passband, ours − jt9 within ±0.4 dB in
every 300 Hz bin. Decodes unchanged: runs 1–4 every station's decode lines identical to `nn_v3_f4bp` apart from the
SNR column. Run 1 34,765 / 26,638 / 1, run 2 29,743 / 21,858 / 1, run 3 28,475 / 21,459 / 1, run 4 49,158 / 35,661 /
2, noise 0 false / 998. Training recordings 18,724 ours (the same; all 10 stations' decode lines identical apart from SNR), AWGN 50% −22.49 dB (unchanged), `ab_run2.sh` + `validate_full.sh nn_v3_snr` PASS, golden C == Python 4/4 with every field equal (`00_40m` 815/815, `08_80m` 629/629, run-2 `02_80m` 754/754, AWGN 429/429). Golden C == Python on every field, SNR included (run-2 `02_80m`
754/754, `ci_smoke` 51/51); `golden_c.py`'s default tag is now `nn_v3_snr`. **C cost +0.8% user CPU** (40 run-1
`01_40m` slots, `--threads 0 --early 141696`, HEAD vs new built side by side, old/new/new/old: 327.6 → 330.2 s; the
floor skips the 19 all-zero segments past the cut). Tests: `tests/test_snr_baseline.py` (white-noise floor, true
SNR on flat noise, a passband slope that the old median got 5 dB wrong, a busy band, the fit range); 97 pass;
`wsjtx/test_sidecar.sh` passes. Python 08:55–15:36 on the mini, no sleep events. The machine was shared from
~09:07 with another session's training and run-1 decodes (load average up to ~280), so the stage times (run 2 60 min,
run 3 61, run 4 125, run 1 102) are not timings.
Next: nothing open here. The decoder plan below is unchanged (Next item 3).

## Live comparison update — done 2026-11-14

Added a third column subscribing to the selected band's FT8 PSK Reporter MQTT feed over TLS, with reconnect.
Reports align by transmitting callsign to either local or remote decodes; unmatched stations stay hidden.
Exact-slot reports accumulate per station. Later QSO messages can use the latest earlier report for up to five
minutes, displayed as `prev Ns` rather than a current-slot count. Slot browsing retains 40 slots with `[` / `]`
and `l` returns to live. Refreshed the UberSDR directory: 719 band entries from 65 receivers across 13 bands.
Validation: 37 focused tests passed (`tests/test_live_compare.py`, `tests/test_receiverbook_directory.py`);
live TLS MQTT reception verified. Full audio/decoder UI operation was not exercised for this change.
Next: observe the context display during a live QSO; the decoder/CPU plan below remains the next decoder work.

## Candidate search to 4000 Hz and WSJT-X's [nfa, nfb] — done 2026-11-14 (tag `nn_v3_f4k`), merged to `main` (`12a4c4a`)

The user noticed we decode only up to ~3 kHz while jt9 goes higher. jt9 searches WSJT-X's [nfa, nfb] (file-mode
default 200–4000 Hz), clamped to 100–4910 Hz (`lib/ft8/get_spectrum_baseline.f90`; a window under 100 Hz wide keeps
its width at the clamped end). Ours was fixed at 150–3100 Hz. Now: default 150–4000 Hz
(`frontend.FMIN_DEFAULT`/`FMAX_DEFAULT`, C `FMIN_DEFAULT`/`FMAX_DEFAULT`); `frontend.search_range(nfa, nfb)` and C
`ft8nn_set_range` / `ft8nn_get_range` apply jt9's clamp; the sidecar searches each request's [nfa, nfb] (before, it
searched 150–3100 and only filtered); `ft8nn_cli --range NFA NFB`, `run_real.py` / `run_ours.py --range NFA,NFB` and
`--fmin`/`--fmax`. The noise-floor band (200–3000 Hz) is unchanged. Tests: `tests/test_search_range.py` (the clamp,
C == Python, synthetic signals at 3.5 and 4.5 kHz found), `wsjtx/test_sidecar.sh` (check 3 against file mode
`--range 200 4000`; a 200–2500 Hz request gives only decodes inside it).
**Every recording we have stops at 3 kHz:** the training set and validation runs 1–4 were taken through a KiwiSDR
200–3000 Hz passband (`collect/kiwi.py` `hi=3000`; `tools/live_compare.py` asks UberSDR for 0–3000 Hz too), so no
dataset can show decodes above 3 kHz and none can be regenerated to - that needs new recordings. Instead, a
**shift test**: 40 run-1 `01_40m` slots moved up 1500 Hz (analytic-signal shift): 92% of the decodes at 1700–2600 Hz
were found again at 3200–4100 Hz and 90% of those at 2600–3100 Hz at 4100–4600 Hz (the lost ones are weak: median
−31 dB vs −17 dB kept), 20 decodes above 3200 Hz up to f0 4500.8 Hz, SNR reads ~2 dB lower there.
Results (the recordings are silent above 3 kHz, so these check that nothing is lost and no false decodes appear; the
small in-band gains come from the candidate-score median being taken over a larger, mostly empty area):
run 2 **29,743 / 21,858 slot-confirmed / 1 unconf** vs `nn_v3_ccrpc` 29,691 / 21,820 / 1 (the same `CQ CR4UVW PI49`);
run 1 34,765 / 26,638 / 1 vs 34,727 / 26,615 / 1 (the same `CQ KR9ZUC/R AO63`); training recordings 18,677 -> 18,724
(jt9-only 198 -> 195); AWGN 50% −22.49 unchanged; noise 0 false / 998; golden C == Python PASS (00_40m 815/815,
08_80m 629/629, run-2 02_80m 754/754, AWGN 429/429); `ab_run2.sh` + `validate_full.sh nn_v3_f4k` PASS (12:35–16:43, no
sleep events); `golden_c.py`'s default tag is now `nn_v3_f4k`.
**C cost** (`ft8nn_cli --threads 0 --time --early 141696`, 40 run-1 `01_40m` slots, the same binary with `--range 150
3100` = the old search, runs old/new/new/old). Measured on the **8-core M1** (4 performance cores), not the M4 mini:
every time is ~1.8× the M4 numbers in Next item 1 for that reason (a first set, run with another process busy, gave
the same times as the idle re-run 17:57–18:14, so load was not the cause). Idle re-run: user CPU 884 -> 911 s
(**+3.0%**), early pass mean 2.79 -> 2.88 s (+3.3%), final pass 3.32 -> 3.41 s (+2.7%); decodes 1,688 early
(identical), 2,189 -> 2,190 total. Scaled to the M4, the early pass goes ~1.53 -> ~1.58 s, still ~1 s inside the
2.6 s before WSJT-X's final request. **On the M1 the early pass (2.8 s, max 3.0 s) already overruns that 2.6 s with
either range**, so WSJT-X there would skip some final requests: the early pass needs a deadline or fewer passes on
slower machines (the CPU work in Next item 2 matters for this too).
**Validation run 5 (2026-11-14 17:15:45–17:45:45 UTC): real audio to 5 kHz.** 16 unseen KiwiSDRs (no site shared
with training or runs 1–4) on 10/12/15/17/20/30/40/60/80 m, recorded through a **200–5400 Hz** USB passband
(`collect/val.py` `PASSBAND`, default now; `collect/kiwi.py` `record_slots(lo=, hi=)`; a probe showed the Kiwi flat to
~5 kHz, −4 dB at 5.0–5.25 kHz, nothing above 5.5 kHz; every receiver delivers to 5 kHz). 1,909 slots (hfunderground
lost 3 to reconnects). jt9 labels at **200–4910 Hz** (`JT9_RANGE`, its ceiling; runs 1–4 used jt9's default
200–4000) by the **WSJT-X fork build** `/Users/jps/wsjtx-prefix/install/wsjtx.app/Contents/MacOS/jt9` (runs 1–4:
WSJT-X Improved 3.0.2, not installed here) - both recorded in `jt9_labels.json`. Local copy
`data/collect/2026-11-14-run5/` (1.5 GB), metadata + MANIFEST in `collect/runs/val5/`; **not yet uploaded** to
`jasiek/ft8-validation-set` (user decision: LFS bandwidth). `tools/live_compare.py` now asks UberSDR/OpenWebRX for
audio to 5000 Hz too. C CLI decodes (`ft8nn_cli --range NFA NFB`, one process per receiver, 8 at a time, ~72 min per
pass on the M1; no sleep events), `data/val/run5/<station>/decodes_<tag>.txt`, logs `data/logs/run5/verify_*.txt`:

| decoder (search range) | decodes | slot-conf | unconf | 150–200 Hz | 3100–4000 Hz (slot-conf) | > 4000 Hz |
|---|---|---|---|---|---|---|
| jt9 (200–4910) | 50,412 | 36,311 | 30 | 14 | 160 (105) | 4 (0) |
| jt9 (200–3100) | 51,084 | 36,823 | 29 | 14 | – | – |
| `nn_v3_f31` (150–3100, old) | 63,499 | 45,131 | 9 | 229 | – | – |
| **`nn_v3_f4k` (150–4000, shipped)** | **63,428** | **45,082** | **9** | 227 | 166 (108) | – |
| `nn_v3_f49` (200–4910) | 63,017 | 44,778 | 9 | 32 | 166 (108) | 1 (0) |

Above 3.1 kHz we match jt9: `nn_v3_f49` finds 160 of jt9's 164 there (the 4 it misses: one weak `active`, three
above 4 kHz that look like jt9 false decodes, e.g. `9C87DEA1733A00A59`, tier n/a); nearly all of it is on two 15 m
receivers (`00`, `09`). At the same search range ours vs jt9 is **+24.3% decodes / +22.6% slot-confirmed**
(150–3100 vs 200–3100). All 9 unconf are the same in every tag; 7 are also jt9's (`E51MWA 21090` ×3, `SPB 73 DSW`
×2, `TNX 73 GL`, `CQ 1F3SW JN03` - unspotted senders or free text, not false); the other two are `HK4QXX 73` and
`5R8KKO R6KNZ/R RR73`.
**Widening costs in-band decodes, for jt9 too** (unlike runs 1–4, whose audio was silent above 3 kHz): inside
200–3100 Hz `nn_v3_f49` has 42 slot-confirmed the old range lacks and misses 350 (net −308, −0.7%), spread over the
band, not at the edges; `nn_v3_f4k` net −155 (offset by its +108 at 3.1–4 kHz: total −49 slot-confirmed, −0.1%);
jt9 200–4910 vs 200–3100 net −617 (−1.7%). Cause: `find_candidates(max_cand=600)` - the cap is full in busy slots
with either range, and the wide search gives 100–190 of the 600 places to (mostly noise) cells above 3.1 kHz, so the
weakest score kept rises from ~1.3–1.6 to ~2.0–2.9 (6 worst slots checked). jt9's candidate cap does the same.
Possible fix (not done; would cost CPU, and the M1 early pass is already over budget): scale `max_cand` with the
searched width or share it per frequency segment; tune it on training recordings, not on run 5.
Next: decide on uploading run 5; jt9's `nagain` re-decode searches only nfqso ± 20 Hz (not done).

## Historical roadmap snapshot (2026-11-12 to 2026-11-15)

Decode count is no longer the target: what other decoders still find and we miss is ~2,500 slot-confirmed pairs
on runs 2–4 (~3% of ours, mostly too weak), and the best remaining lever is worth +0.3% (see "Decided against"
below). The work is now live operating and CPU, in this order (items 1 and 2 are done; start with item 3):

1. **Early pass (plan 6a) - DONE in Python, C and the sidecar 2026-11-13, merged to `main` (`b6b3a4d`
   measurements, `bc956b9` C + sidecar).** WSJT-X asks for decodes at ~11.8 s, ~13.5 s and 14.4 s into the period; the user wants some
   decodes early provided it costs no time. Now: the 11.8 s request gets a short early pass
   (`ft8nn_decode_early` / Python `run_real.py --early-final`: two subtraction passes on the audio so far, no
   co-channel or repeat stage, NN feature median over the arrived symbols, no CQ AP / OSD on BP sums / wide-window
   erasure OSD), the 13.5 s request nothing, and the final request `ft8nn_decode_final`, which subtracts the early
   decodes first and reports only what it adds. **C timing** (40 busy run-1 `01_40m` slots, M4 performance cores,
   idle, awake, repeated runs identical): early pass 1.53 s mean / 1.63 max after the request (the final request
   comes 2.6 s after it, and WSJT-X skips a request that arrives while we are busy), first decodes 0.2 s in, 1,688
   decodes = 78% of today's 2,157; final pass 1.85 s mean (today 2.80-2.87); total 2,189 (+1.5%), CPU 491 vs ~415
   s (+18%). So for a busy slot: first decodes at ~12.0 s instead of ~14.6, 78% out by ~13.4 s, the last at ~16.3
   instead of ~17.2. **Runs 2–4 pooled** (the live flow, context from the union): **107,620 / 79,115
   slot-confirmed / 1 unconf vs `nn_v3_ccrpc` 107,108 / 78,782 / 4** (the 1 is `TNX 73 GL`, also in the full
   decode); runs 2 / 3 / 4: 29,855 / 21,935 / 0, 28,489 / 21,471 / 0, 49,276 / 35,709 / 1. Checks: C == Python
   in every field (`tools/golden_c.py real --early 141696`: run-1 01_40m 1,060/1,060, run-2 02_80m 761/761, also
   `--threads 0 --stream`), `ci_smoke.py` 51/51 (default path unchanged), `wsjtx/test_sidecar.sh` all checks on
   training slots and as CI runs it (new 4b: `fake_wsjtx --sequence` = file mode `--sequence`, nothing at 13.5 s,
   no message twice). The user chose a fixed two-pass early pass over a time deadline (deterministic, ~1 s
   margin). A four-pass early pass with the co-channel and repeat stages found more (runs 2–4 108,058 / 79,397 / 1,
   measured with the early decodes and context taken from separate runs) but takes 2.7 s, past the final request.
   **Live run in WSJT-X: done (user, 2026-11-13).** (Rebuild for a live run: `make -C c
   ORT_PREFIX=$PWD/third_party/onnxruntime` and `make -C wsjtx ORT_PREFIX=$PWD/third_party/onnxruntime`; early
   passes are on by default, `--no-early` turns them off, `-v` logs each pass's timing and the sidecar warns when
   an early pass outlasts the 2.6 s.)
2. **Win back the C cost of today's two stages without losing decodes - DONE 2026-11-15: −40% CPU per busy slot
   (301.2 -> 180.8 s per 40 busy run-1 slots at 1 thread), the same decodes; the rest parked (end of this item).**
   `nn_v3_ccrpc` costs **+17% CPU** per
   busy slot against `nn_v3_dtcrp` (timing below). Profile first: the co-channel stage's `data_sync` search
   (`c/src/frontend.c`, sliding DFT), its NN hypotheses (~10 per decode cell, ~280 per busy slot), and the last
   pass now always being subtracted (~11 ms per decode under load, ~53 decodes per slot here). Then cut what is
   cheap to cut (e.g. skip cells whose residual near f0 is at the noise floor, fewer refinement points, cheaper
   subtraction of the last pass), Python first, accepting a change only if decodes stay identical or the A/B
   still passes. Python: `ft8nn/decoder.py` `_cochannel_stage`, `COCHANNEL*`; `ft8nn/frontend.py` `data_sync`.
   **Step 1 done 2026-11-13 (tag `nn_v3_ccg`, `0a9bcd0`; accepted, all checks below).** Profile
   (`FT8NN_PROFILE=1`, 40 busy run-1 `01_40m` slots, 1 thread, idle M4): of 301.2 s user CPU the 4 passes take
   238.9 s, **the co-channel stage 41.0 s** (34,569 NN hypotheses, ~9 per decode cell, for 39 decodes; its CPU is
   almost all NN: all-core split NN 43.7 s, BP/OSD 4.8 s, data-sync search 2.4 s wall), subtraction 18.3 s (all
   passes; the last pass's share is small), the repeat stage and the rest ~3.5 s. So the +17% is the co-channel
   stage. **Change: each peak's own hypothesis goes to the NN first, its 8 neighbours (±0.4 Hz × ±1 sample) only
   if that one's expected errors are below 66** (`COCHANNEL[6]`, C `CC_NB_GATE`). Chosen on all of run 1 (C, a
   temporary per-group log): of the stage's 322 decodes 206 come from the peak itself (expected errors ≤ 39.3,
   kept whatever the gate) and 116 from a neighbour of a peak at ≤ 61.8; 65% of the 53,221 peaks are at ≥ 66
   (gate 62 would also lose none but sits on the 61.8 edge; 60 loses 1). Result: C decodes **byte-identical** on
   all of run 1 (1,077 slots, 34,727 decodes) and on the 40 slots; stage NN hypotheses 41.9% of before; 40 slots
   at 1 thread **301.2 -> 283.9 s user CPU (−5.7%)**, stage 41.0 -> 23.2 s, peak RSS 519 -> 478 MB. That wins
   back about a third of the +17%. **Acceptance (Python, 18:43–22:40, no sleep events): every decode file
   byte-identical to `nn_v3_ccrpc`** - runs 1–4 all 45 station files (`data/logs/nn_v3_ccg/diff_vs_ccrpc.txt`)
   and the 10 training recordings; noise 0 false; run 2 29,691 / 21,820 / 1, runs 2–4 pooled 107,108 / 78,782 / 4,
   run 1 34,727 / 26,615 / 1, AWGN 50% −22.49; golden C == Python 4/4 PASS (`tools/golden_c.py` default tag now
   `nn_v3_ccg`). `nn_v3_ccg` was the reference tag until the rebase onto the search-range change (2026-11-14):
   the gate changes no decodes, so the combined code should reproduce `nn_v3_f4k`, now `golden_c.py`'s default.
   **Step 2 (the stage's remaining 23 s) closed 2026-11-14, nothing worth cutting:** trying the 4 axis neighbours
   first and the diagonals only for promising peaks saves 13% of the stage at a lossless setting (~1% of all CPU),
   and every decoding peak scores near `CC_MIN`, so the data-sync score cannot screen centres. Found on the way
   (an idea for more decodes, not CPU): 96 of the 116 neighbour decodes on run 1 are one baseband sample *before*
   the data-sync peak (offsets 1, 4, 6), so the peak sits systematically a sample late; centring on peak −1 might
   decode more of them at the centre.
   **Step 3 (the passes) started 2026-11-14.** Function profile (macOS `sample`, 1 thread, 40 slots, after step
   1): NN in ONNX Runtime 38% of CPU, of which **LayerNorm ~13%** (ORT's own per-op profiler at batch 32: 36% of
   the model's time, more than all the MatMuls at 15.5%); NN features 6% (**`qsort` for one median: 4%**); BP 21%
   (`expm1`/`log` for tanh/atanh 15%); Costas fine sync 10%; co-channel stage 8%; candidate search 7%
   (`score_item` 6%); subtraction 6%; OSD 0.7%. Two exact cuts done (in the commit after `77a6373`):
   (a) **`tools/export_onnx.py` writes every LayerNormalization out as ReduceMean/Sub/Mul/Add/Sqrt/Div**
   (`unfuse_layernorm`; same function, ORT does not re-fuse it; `--fused-layernorm` reproduces the old file byte
   for byte) and `models/v3/ft8nn.onnx` is re-exported from the unchanged `model.pt` (max |onnx − torch| 1.43e-5,
   was 1.81e-5). Python (torch) is untouched. 26% faster per NN batch of 32.
   (b) **`nn_features` takes the median with a selection (`select_f`) instead of `qsort`**: the same element (unit
   test 200,000 random / duplicate / sorted arrays, 0 mismatches).
   40 slots, 1 thread, user CPU (two runs each, reversed order, no sleep inside either): gate + old onnx 287.1 s;
   + new onnx 253.8 / 256.9; **+ selection 246.8 / 246.2 s, −14.2% on top of step 1 and −18.2% against the 301.2
   s before it - below `nn_v3_dtcrp`'s 262.8 s, so the +17% is fully won back**; decodes identical in all runs.
   Checks: C with the new onnx against Python `nn_v3_ccg` on **every slot of runs 1–4 and the training recordings**
   (55 stations, 6,576 slots, 160,513 decodes; `golden_c.py real --n 1000 --threads 1`): payload, f0, DT, method
   and SNR equal for all; 4 decodes differ only in the text of a 10-bit hashed call (`DO6THI RR73; AP5ARS
   <4O7CC>` in C `<RX3ASQ>`, twice, and `<9X5KM>` / `<BI2QFV>`, twice) - the old onnx gives the same 4, so it
   predates this change (see "Known C/Python difference" below); the 4 standard golden tests + the 40 slots on all
   cores with `--stream` PASS with `MallocScribble`; `wsjtx/test_sidecar.sh` all checks.
   (c) **BP stops a run that is going nowhere (tag `nn_v3_bps`):** after 8 iterations in a row without fewer
   unsatisfied parity checks, once ≥ 5 iterations are done and > 15 checks are unsatisfied (`ldpc.BP_STOP =
   (8, 5, 15)`, C `BP_PATIENCE` / `BP_MIN_ITER` / `BP_FLOOR`; WSJT-X's `bpdecode174_91` does the same with (5,
   10, 15)). Nearly every BP run is a noise hypothesis that never converges and ran all 30 iterations. Chosen on
   run 1 (a temporary C tally of 64 rules over all 10.2M BP runs, 39,561 converging): WSJT-X's own (5, 10, 15)
   would cut off 55 convergences; (8, 5, 15) cuts off 2 and keeps 40% of the iterations; (8, 15, 15) cuts off none
   and keeps 54%. Decoded in C on run 1: (8, 15, 15) byte-identical, (8, 5, 15) the same 34,727 messages with 2
   labels `bp0` -> `osd0` (OSD finds the codeword BP was stopped short of). 40 slots, 1 thread: **246.5 -> 207.1
   s user CPU (−16.0%)**; (8, 15, 15) 216.9 s (−12.0%), the fallback had runs 2–4 lost anything. **Acceptance
   (Python, 18:33–21:30, no sleep events): every decode in runs 1–4 and the training recordings is the same
   message at the same f0, DT and SNR as `nn_v3_ccg`**; 46 of 55 files byte-identical, the other 9 each one
   method label (8 `bp0` -> `osd0`, 1 `bp_cx0` -> `osd_cx0`; `data/logs/nn_v3_bps/diff_vs_ccg.txt`); noise 0
   false; run 2 29,691 / 21,820 / 1, runs 2–4 pooled 107,108 / 78,782 / 4, run 1 34,727 / 26,615 / 1, AWGN 50%
   −22.49; golden C == Python 4/4 PASS. All of this was measured on the code before the rebase onto the
   search-range change (`nn_v3_f4k`), against `nn_v3_ccg`; `golden_c.py` keeps `nn_v3_f4k` until the combined
   check (In flight) gives the combined code a Python reference tag - done 2026-11-15: `nn_v3_f4bp`.
   **Item 2 to here: 301.2 -> 207.1 s per 40 busy slots at 1 thread (−31%), the same decodes.**
   (d) **Candidate search: the median of the 7 other tones by a fixed network** (2026-11-15, on `main` with the
   4 kHz search). Fresh profile (`sample`, 1 thread, 40 slots, `main` `b122d09`): NN in ONNX Runtime 37.6%, Costas
   fine sync 14.4%, BP 13.0%, candidate search 11.4% (**`score_item` 9.7%, the hottest function of our own
   code**), FFT 9.3% (spread over sync, subtraction, baseband), subtraction 8.5%, co-channel stage 8.3%.
   `score_item` took each cell's median with an insertion sort, whose data-dependent branches mispredict and keep
   the loop over frequency bins scalar; now 13 `fminf`/`fmaxf` compare-exchanges (`frontend.c` `median7`), the
   same value (0 mismatches against the sort over all 5,040 orderings, all 2,187 three-valued inputs and 2M random
   ones), added in the same order, so the scores and every decode are unchanged; Python's `np.median` is
   untouched. 40 slots, 1 thread: **216.6 -> 194.2 s user CPU (−10.3%)**, decodes identical; golden C == Python
   (`nn_v3_f4bp`) 5/5 PASS with `MallocScribble` (00_40m 815, 08_80m 629, run-2 02_80m 754, AWGN 429, run-1
   01_40m 2,164 on all cores with `--stream`). The 4 kHz search had cost these slots 207.1 -> 216.6 s (+4.6%);
   this more than pays it back: **item 2 now 301.2 -> 194.2 s (−36%)**.
   (e) **Costas fine sync slides its DFTs along DT** (2026-11-15). `fine_sync2` correlated each candidate's three
   Costas arrays against 51 df × 25 dt points, recomputing every symbol's 32-sample DFT at each dt; now each is
   computed directly at the first dt and slid one sample at a time to the other 24 (Z(p+1) = e^{iw} (Z(p) − y_p K_0
   + y_{p+32} K_32), the method `data_sync` already uses), about 10× fewer operations for the grid. Not bit-exact:
   the grid values move by ≤ 9.1e-13 relative (5.1M cells checked against the direct sum); Python keeps its matrix
   product. 40 slots, 1 thread: **194.2 -> 180.8 s user CPU (−6.9%)**, decodes identical. C against Python
   `nn_v3_f4bp` on **every slot of runs 1–4 and the training recordings** (55 stations, 07:30–08:47) and AWGN
   (429/429): equal in every field but 6 lines, all known C/Python differences that predate this change: 5
   hash-collision texts (below) and one decode Python has and C has not (next paragraph); the C build before the
   change gives the same output on that station line for line. **Item 2 now 301.2 -> 180.8 s (−40%).**
   **Item 2 closed 2026-11-15 (user: good enough).** Parked, each not bit-exact, so each needs Python first, the
   C == Python check and the A/B; about −10% together, estimated from the `b122d09` profile: (1) BP's tanh/atanh
   (`expm1` + `log` per message, ~17 s of the 180.8) by a fast approximation, −4 to −6%; (2) fine sync's fractional
   shift (a forward and an inverse 3,200-point FFT per hypothesis, after a per-sample `cos`/`sin` rotation), e.g.
   the shift on the spectrum the downsample already has, −3 to −4%, but rotate and shift no longer commute at the
   window edges; (3) subtraction (~15 s, FFT-based), −2 to −3%, not profiled. The one big lever left, fewer NN
   hypotheses (a screen before the NN, which is ~45% of CPU now), changes which hypotheses are tried: a decoder
   change with a decode / false-decode trade, not an optimisation. Not measured after item 2: the all-cores and
   early-pass timing of Next item 1 (`ft8nn_cli --threads 0 --time [--early 141696]` on the 40 slots).
   **Known C/Python difference 2 (found 2026-11-15, from `nn_v3_f4k` on):** Python decodes `CQ EK/RX3DPK` at run 2
   `00_40m` 22:38:00 (`osd0`, −37.1 dB, 2713 Hz) and C does not, with the old onnx too: a decode at an OSD gate's
   edge, tipped by the ~1e-5 difference between PyTorch's NN and ONNX Runtime's. 1 of 160k decodes.
   **Known C/Python difference (found 2026-11-14, old):** when two calls heard earlier share a DXpedition
   message's 10-bit hash, C and Python print different ones (both keep the most recently learned call per hash,
   but they learn the decodes of a slot in a different order; `c/src/unpack.c` `ht_add` / `ft8nn/message.py`
   `HashTable`). Text only, 4 of 160,513 decodes; the 20-slot golden tests never reached it. Small fix to look at:
   learn in the same order on both sides.
3. **Send context, repeat and co-channel decodes with their pass, not at the end of the slot.** They go out in the
   stream's `pass = -1` batch today (plan 6 step (1) (a)); they are the QSO-relevant ones (a station answering).
   First measure how often the final `drop_ctx_dupes` actually drops one, then decide whether streaming them
   earlier is worth that risk (the sidecar protocol cannot retract a decode).

**Idea to explore (user, 2026-11-13): prioritise the decodes addressed to us.** A reply to our call is the one decode
whose timing matters: WSJT-X's auto-sequencer must see it before our next transmission starts, or it repeats the old
message and the QSO loses a cycle; everyone else's decodes (band activity, PSK Reporter) can come at the end. WSJT-X
already sends `mycall` / `hiscall` / `hisgrid` with every request, and the sidecar ignores them (`wsjtx/README.md`).
Shape: a small targeted early pass at 11.8 s - candidates near the QSO partner's frequency first, plus a MyCall
a-priori (first call field pinned to our 28 bits, WSJT-X's "a2"; same machinery as context AP, plan 8
`ft8nn_set_mycall`) - a fraction of a second instead of the ~2.7 s full early pass, so it cannot collide with the
14.4 s request; the full early pass then becomes optional (band display), under a deadline if at all. Risk: a false
"reply to us" is the worst false decode (the auto-sequencer acts on it), so gate it like context AP and measure on
runs 2–4 pooled with each receiver's real QSO partners as "my call" and other receivers' calls as the null.

**Decided against (user, 2026-11-12):** more lag tracks per frequency in the candidate search (+0.26–0.37% decodes
pooled, more CPU per pass) and a look-back repeat stage (+0.53%, offline only, no use live). Numbers:
`docs/miss-profile-dtcrp.md`.

**C timing of `nn_v3_ccrpc` (2026-11-12 18:39–18:52, Mac mini M4, idle, `caffeinate -dims`, no pmset sleep
events).** `ft8nn_cli --time`, run 1 `01_40m` first 40 slots in time order, `7d17447` (`nn_v3_dtcrp`) vs
`6a55f27` (`nn_v3_ccrpc`) built side by side in scratch worktrees, run before/after/after/before; s per slot:

| | `nn_v3_dtcrp` | `nn_v3_ccrpc` | change |
|---|---|---|---|
| 1 thread mean / max | 6.58 / 7.49 | 7.71 / 8.58 | +17% |
| 1 thread user CPU (40 slots) | 262.8 s | 307.8 s | +17% |
| all performance cores (`--threads 0`) mean / max | 2.42 / 2.73 | 2.80 / 3.09 | +16% |
| all cores user CPU | 349.9 s | 408.6 s | +17% |
| decodes | 2,110 | 2,157 | +2.2% |
| peak RSS 1 thread / all cores | 438 / 711 MB | 483 / 717 MB | |

Decodes are identical at 1 thread and at all cores for each version. Every slot stays far inside WSJT-X's 15 s.
Reproduce: `git worktree add --detach <dir> <rev>`, `make -C <dir>/c ORT_PREFIX=$PWD/third_party/onnxruntime`,
then `/usr/bin/time -l <dir>/c/build/ft8nn_cli --threads N --time models/v3/ft8nn.onnx <first 40 wavs of
datasets/ft8-validation-set/recordings/01_40m_*/slots>` (per-slot `time` lines on stderr).

Last updated 2026-11-22 (**ONNX audit**: no compromise found on the M1; ONNX Runtime's telemetry to Microsoft turned off in libft8nn and the Python tools; section at the top). Before that 2026-11-19 (**ONNX Runtime from NuGet**: the GitHub repo and its releases are gone; same build, pinned SHA-256, section at the top). Before that 2026-11-16 (**SNR reports in line with jt9, tag `nn_v3_snr`**: jt9's local noise floor instead of
one median per slot, measured as jt9 does on the first 11.8 s; runs 2–4 ours − jt9 −3.9 → +0.1 dB, slope 0.75 →
0.99, decodes unchanged; section at the top). Before that 2026-11-15 (**Next item 2 closed at −40% CPU per busy slot
with the same decodes; the remaining, non-exact leads parked**; next is item 3). Before that 2026-11-15 (**Costas fine sync slides its DFTs along DT, −6.9%
CPU per busy slot, decodes identical; item 2 −40%**, Next item 2 step 3 (e)). Before that 2026-11-15 (**candidate-search median by a network,
−10.3% CPU per busy slot, decodes identical**, Next item 2 step 3 (d)). Before that 2026-11-15 (**combined check of `main` passed, tag `nn_v3_f4bp`**: the search to 4 kHz plus item 2's CPU
changes give `nn_v3_f4k`'s decodes on runs 1–2 and training (3 labels bp -> osd); first runs 3–4 numbers for the
4 kHz search, runs 2–4 pooled 107,376 / 78,978 / 4; see "In flight"). Before that 2026-11-15 (**BP stops hopeless
runs early, tag `nn_v3_bps`**, Next item 2 step 3 (c): 40 busy slots
at 1 thread 246.5 -> 207.1 s user CPU, the same decode messages everywhere, 9 of 160k relabelled bp -> osd; item 2
total −31%; measured before the rebase onto the search-range change, combined check pending, see "In flight").
Before that 2026-11-14 (**validation run 5 with audio to 5 kHz; the candidate cap makes a wider search cost in-band decodes**, section at the top). Before that 2026-11-14 (**LayerNorm written out in `models/v3/ft8nn.onnx` and the NN-feature median by
selection**, Next item 2 step 3: 40 busy slots at 1 thread 287.1 -> 246.5 s user CPU, decodes identical on every
slot of runs 1–4 and training; with step 1, −18.2%, below `nn_v3_dtcrp`). Before that 2026-11-14 (**candidate search to 4000 Hz and WSJT-X's [nfa, nfb], tag `nn_v3_f4k`**). Before that 2026-11-13 (**co-channel neighbour
gate, tag `nn_v3_ccg`**, Next item 2 step 1: −5.7% CPU per busy
slot, decodes identical to `nn_v3_ccrpc` on runs 1–4, training and AWGN in Python and C; the WSJT-X live run of
item 1 marked done). Before that (**early pass in C and
the sidecar: two-pass early pass at 11.8 s, final pass with its decodes as prior**, Next item 1). Before that (**early pass measured in Python**, plan 6a). Before that (**C timing of
`nn_v3_ccrpc` and the next plan**, above). Before that (**repeat stage scores only competitors a station could send, tag `nn_v3_ccrpc`** (plan
12): a CQ's competitors no longer include `CQ K1ABC R FN42` or `CQ K1ABC RR73/-12`, which had beaten the margin on
226 of the 320 repeats lost that way; a CQ-only sender then needs ρ ≥ 0.50 (`REPEAT_SOLO` 0.35), set on the run-1
wrong-receiver null (0 of 223,643, as before); runs 2–4 pooled **107,108 / 78,782 / 4** (+557 decodes / +458
slot-confirmed over `nn_v3_cc`, the same four unconfirmed, 0 stale of 319 checkable; +24.2% / +23.2% over jt9,
+14.7% over JTDX's defaults, +9.6% over its ceiling); run 1 34,727 / 26,615 / 1 (+142 / +110); C golden PASS;
`validate_full.sh nn_v3_ccrpc` PASS. Also the **runs 2–4 miss profile** (`docs/miss-profile-dtcrp.md`): the
2,495 slot-confirmed pairs jt9, JTDX or deep JTDX get and `nn_v3_dtcrp` missed, by mechanism and ranked lever; and
the 12 doubtful `rp` decodes checked in the audio: none false. Before that **co-channel retry shipped, tag `nn_v3_cc`** (plan 7.1 item 1c): after the last pass, every
decode's own cell is searched in the residual with a data-symbol sync metric for a second station whose sync the
subtraction took away; runs 2–4 pooled **106,551 / 78,324 / 4** (+477 decodes / +302 slot-confirmed over
`nn_v3_dtcrp`, unconfirmed the same four; +23.5% / +22.5% over jt9, +14.1% over JTDX's defaults, +9.0% over its
ceiling); the plausibility rules now also check non-standard-call, DXpedition, RTTY Roundup and EU VHF messages
(plan 7.4); C port golden PASS (1 thread and 4 threads streaming); `validate_full.sh nn_v3_cc` PASS: run 1 34,585 / 26,505 / 1 (+290 / +206), training recordings 18,489 -> 18,563 (jt9-only 209 -> 197), AWGN identical. Before that **README gains a JTDX section**: per-run tables of jt9 / JTDX defaults / JTDX deep / `nn_v3` /
`nn_v3_dtcrp` and ft8nn's margin over JTDX. Before that **rebased onto `main` and measured together with DT re-centring**: tag `nn_v3_dtcrp`, runs
2–4 pooled **106,074 / 78,022 / 4** (+23.0% / +22.0% over jt9; +13.6% over JTDX's defaults, +8.6% over its ceiling),
run 1 / training / AWGN identical to `nn_v3_rpf`, golden PASS on the threaded C (1 thread and 4 threads streaming).
Before that **repeat stage shipped** (plan 12, tag `nn_v3_rpf`, Python + C, golden PASS): a context
message from 30/60 s earlier is tested as a whole known codeword on the residual; runs 2–4 pooled 100,630 → **105,154
decodes (+4.5%)**, slot-confirmed 73,876 → **77,369 (+4.7%)**, unconf 3 → 4 (the new one an ordinary `osd0`, not
the stage); now +21.9% over jt9, +12.6% over JTDX's defaults and +7.6% over JTDX's ceiling. Before that **where the
JTDX-only confirmed decodes come from** (plan 12): 55% are exact repeats of our own decodes 30/60 s earlier that
context AP misses. Before that **compared against JTDX and FT8TW on the unseen validation runs** (plan 11,
`docs/decoder-comparison.md`): pooled over runs 2+3+4, `nn_v3` is +7.8% decodes / +6.8% slot-confirmed over JTDX
2.2.x at its defaults, which is itself +8.3% over stock jt9, and **+3.0% / +2.4% over JTDX at its ceiling**
(`-w -c 3 -s 2`, now measured on all three runs: 44 unconfirmed against our 3); FT8TW publishes no decoder source, so
ft8_lib stands in for it and finds half as much as we do. Before that **decoding runs on every performance core and streams within a pass**, plan 6 step (3):
same decodes in every field, 0.3% more instructions; 40 busy run-1 `01_40m` slots through the sidecar on the M4 mini
with other jobs running, median time to first decodes 5.20 -> 0.33 s, whole slot 13.0 -> 4.6 s, every decode within
WSJT-X's 15 s. Before that **Windows CI added**: x64 MinGW-w64 build, C == Python 57/57 on
synthetic slots, plan 3c. Before that **decodes now stream to WSJT-X pass by pass**, plan 6 step (1): on 40 busy slots
median time to first decodes 14.05 -> 5.26 s, and decodes shown within WSJT-X's 15 s timeout 79.5% -> 98.0% on
this M1. Before that **remaining misses re-profiled, plan 7.1 item 1c**: 96-98% of jt9-only decodes are spot-confirmed real; the biggest fixable class is co-channel collisions, ~400 pooled, diagnosed but parked because the whole jt9-only pool is now ~1.3% of our decodes - **next is low-latency decoding, plan 6**. Before that **DT re-centring shipped**, `dt_recenter=0.8`, tag `nn_v3_dtc`, plan 7.1 item 1b: the
candidate window follows the median DT of the decodes already in hand, so receivers whose clock or audio stream is
off are decoded instead of half-missed - +504 decodes on run 4's `08_12m` and +305 on run 3's `03_20m`, pooled runs
2+3+4 now +17.6% over jt9 with unconf still 3, and run 1 / training / AWGN bit-identical because the gate cannot arm
there. The user authorised this one commit and the fast-forward merge into `main` conditional on `validate_full`
passing, which it did; asking resumes for every commit after it. Before that **the two fading sets re-measured with `models/v3`**: moderate −20.12, disturbed −20.16,
so 0.72 and 0.97 dB over jt9, and the README table is now all current measurements. Before that **validation run 4
scored with `nn_v3`**: 45,744 decodes vs jt9's 38,432, +19.0%, 2
unconfirmed; the results vs stock jt9 are now summarised in `README.md`. Before that **`wsjtx/ft8nn_sidecar`**:
the decoder as WSJT-X's external FT8 decoder,
`WSJTX_FT8_DECODER`, plan 9; before that **`models/v3` shipped**: v2 fine-tuned with real receiver noise, tag `nn_v3`, plan 7.5,
validation run 3 and a 10,000-slot noise-only set, data repos as submodules in `datasets/`).

## Improve loop (2026-11-05 on the Mac mini, user-approved) — FINISHED 18:40, stop condition (1) met

Each iteration: one idea in Python + C → `tools/ab_run2.sh TAG` → if it passes, `tools/validate_full.sh TAG` → commit
+ update this file (commits without asking are approved for this loop only). Stop at the first of:
(1) `nn_v2_eh` committed **and** run 2 slot-confirmed ≥ 19,500 with unconf ≤ 1 and noise 0 false;
(2) 3 consecutive ideas fail the A/B; (3) about 8 h of loop time. Log every tried idea and its numbers here.
Running directly on the mini (M4 4P+6E, `WORKERS=10`): quick A/B ~50 min, full check another ~1.5 h
(background Spotlight/Siri load can slow it a lot).
Local CI: `act push -j build-test --matrix os:ubuntu-24.04-arm -P ubuntu-24.04-arm=catthehacker/ubuntu:act-24.04
--container-architecture linux/arm64 --container-daemon-socket -` (Colima running; DOCKER_HOST=unix://$HOME/.colima/default/docker.sock).
Mini needs `.python-version` 3.12 and `tools/get_onnxruntime.sh` (official ONNX Runtime); WSJT-X 3.0.2 (Improved) installed, all 26 tests pass;
decodes verified identical to the main machine.

## Historical log (2026-11-09 to 2026-11-15, archived v1 runs 1–4)

- **Combined check done 2026-11-15 (tag `nn_v3_f4bp`, `main` `253b9d7`: search to 4 kHz + co-channel gate +
  faster NN + BP stop; Python 03:44–07:05 on the mini, no sleep events).** Against `nn_v3_f4k` (copied from the
  M1): runs 1 and 2 and the 10 training recordings give the same decodes - 25 of 28 files byte-identical, the
  other 3 one method label each (`bp0` -> `osd0`: `9Y4C K9AI EM58`, `K1RAH VA3TS R+00`, `KG4ORR W4LAW EM74`, the
  same 3 BP stop gave on the old base); run 1 34,765 / 26,638 / 1, run 2 29,743 / 21,858 / 1, noise 0 false / 998,
  AWGN 50% −22.49, golden C == Python 4/4 PASS (`golden_c.py`'s default tag now `nn_v3_f4bp`). Runs 3 and 4 had
  never been decoded with the 4 kHz search: run 3 **28,475 / 21,459 / 1** (`nn_v3_bps`, old range: 28,418 /
  21,421 / 1), run 4 **49,158 / 35,661 / 2** (48,999 / 35,541 / 2); the wider search reshuffles in-band candidates
  there (run 3: 374 decode lines only in the old, 431 only in the new; run 4: 1,759 / 1,918) for a net gain.
  **Runs 2–4 pooled: 107,376 / 78,978 / 4** (old range 107,108 / 78,782 / 4: +268 decodes, +196 slot-confirmed,
  the same 4 unconfirmed). Logs `data/logs/nn_v3_f4bp/` (`diff.txt`). Rerun 2026-11-18 at `53840d8` (`ab_run2.sh` +
  `validate_full.sh`, 13:51–15:39, no sleep events): all 28 run-1/run-2/training decode files byte-identical to
  `nn_v3_snr`, golden 4/4 PASS - the results reproduce.
- **Validation set expanded 2026-11-09.** Run 3 (`$V/run3`, data repo `794a63d`): 12 fresh Kiwis, none at a training,
  run-1 or run-2 site, Mon 05:32–06:02 UTC (run 2 was Wed 22:30): Oceania/Asia/Qatar daytime 20/15/10 m, Europe dawn
  40 m and 60 m (new band), western USA 80 m. jt9 23,524 decodes / 17,888 slot-confirmed / 17 unconf, the size of run 2
  (24,291 / 17,993 / 16). `nn_v2_pl`: 26,535 / 19,982 / 1 (`CQ K39HUN FG27`), `nn_v3` 26,688 / 20,105 / 0; noise10k 0 false for both. Treat it like run 2: never train or tune on it. Judge
  false-decode changes on runs 2–4 pooled (jt9 62 unconf of 84,618 checkable decodes, `nn_v3` 3). Noise-only: `data/bench/noise10k` (10,000 slots, seed 19, README); the
  `data/bench/noise` set is 100 slots (its "998" counts the invisible −80 dB signals, 10 per slot), so 0 false there
  only bounds the rate below ~3 per 100 slots; 0 on noise10k bounds it below ~3 per 10,000. Run 4 (`$V/run4`, data
  repo `0635402`, unpacked here 2026-11-09):
  15 more fresh Kiwis (no training, run-2 or run-3 site), Mon 15:00–15:30 UTC: European afternoon / US morning on
  20/17/15/12/10 m, Alberta 40 m, Okayama 80 m. jt9 38,432 / 28,053 / 29 unconf (all garbage calls), the biggest run;
  runs 2–4 together are about 3.5× run 2's checkable decodes. **Scored with `nn_v3` 2026-11-09:** 45,744 decodes /
  33,070 slot-confirmed / 2 unconf (`CQ U87GYB/R LC30` at 07_20m, `TNX 73 GL` at 09_15m), i.e. +19.0% decodes and
  +17.9% slot-confirmed over jt9, the largest gain of the four runs (its afternoon high bands are also the busiest
  audio we have, up to 45 decodes per slot); jt9-only 948, 59 of them at ≥ 0 dB; ours-only 8,259, 99% naming a
  callsign jt9 heard at that receiver. Decoding it took 1 h 40 min for 1,790 slots with `--workers 6` on an
  8-core M1 (not the mini; 35 min of that went on the three busiest stations alone, at ~45 decodes per slot), so
  estimate a run from its decodes per slot, not its slot count.
- **Compared against JTDX and FT8TW 2026-11-10 (plan 11).** Report: `docs/decoder-comparison.md`. Runs 2+3+4
  pooled (4,302 slots, 36 unseen receivers), the same slots and the same scorer as the `nn_v3` and jt9 numbers
  above, so the rows are directly comparable: ft8_lib 49,835 decodes / 37,113 slot-confirmed / 4 unconf; jt9
  86,247 / 63,934 / 62; **JTDX at its own defaults 93,392 / 69,159 / 11; `nn_v3` 100,630 / 73,876 / 3**, i.e. ours
  is +7.8% decodes and +6.8% slot-confirmed over JTDX while JTDX is +8.3% over jt9 — about half of our margin over
  WSJT-X is margin JTDX also finds. Per run, ours vs JTDX: run 2 +7.2%/+6.5%, run 3 +5.6%/+5.1%, run 4
  +9.4%/+8.1%. **JTDX at its ceiling** (`-w -c 3 -s 2`: SWL mode, 9 subtraction passes, `lft8subpass`), completed
  on all three runs 2026-11-10 on the Mac mini (whole comparison re-run there: jt9, JTDX defaults, `nn_v3` and runs
  2–3 deep all reproduced the first machine's numbers exactly), buys **+4.6% decodes / +4.3% slot-confirmed**
  over its own defaults for 5× the CPU (20.5 vs 4.0 s/slot/core on the M4; 71.8 + 74.2 + 89.7 min), and pays for
  it in false decodes: unconf 1→16 (run 2), 3→9 (run 3), 7→19 (run 4). Pooled: deep JTDX 97,711 / 72,160 / **44**,
  defaults 93,392 / 69,159 / 11, jt9 86,247 / 63,934 / 62, `nn_v3` 100,630 / 73,876 / **3** — ours is **+3.0%
  decodes / +2.4% slot-confirmed** ahead of JTDX's ceiling (run 2 +2.8%, run 3 +1.4%, run 4 +4.0%) with a
  fifteenth of its false decodes. **Overlap** (slot, sending callsign), `tools/compare_decoders.py`: vs default
  JTDX, both 87,232, JTDX-only 4,955 of which **3,069 slot-confirmed**, ours-only 11,413 (7,840 slot-confirmed);
  vs deep JTDX, deep-only 6,035 (3,780 slot-confirmed, 38 unconf), ours-only 8,270 (5,577, 2 unconf). The
  JTDX-only slot-confirmed decodes are real signals a classical decoder gets from the same audio and we miss —
  the best list of recoverable misses we have (plan 7.1 territory).
  Two findings worth keeping: (a) over half of JTDX's output (`^`, 53.8%) comes from its `ft8sd1`/`ft8mf1`/
  `ft8mfcq` tone-matching stages, which bypass the LDPC CRC entirely, and PSK Reporter contradicted **none** of
  50,350 checkable ones — every false decode JTDX makes comes from its ordinary BP/OSD path; (b) JTDX misses 3,449
  of jt9's callsign-slots, **228 of them at ≥ 0 dB**, the same class of strong miss as plan 7.1 — strong signals
  two independent decoders disagree on are worth a look.
- **Fading sets re-measured 2026-11-10.** `models/v3` on regenerated moderate and disturbed sets (seeds 2, 3):
  50% −20.12 and −20.16, 90% −17.48 and −18.09, 0 false decodes; the AWGN control reproduced −22.49 / −21.24
  exactly, so the regenerated sets equal the originals and the recorded jt9 baselines (−19.40, −19.19) still apply.
  Generating all three sets took 78 s and decoding them 11 min with `--workers 6` on the 8-core M1 (synthetic slots
  carry 10 signals, so they cost about a third of a busy real slot). `data/bench/{awgn,moderate,disturbed}` now
  exist on this machine again; `data/bench/noise10k` does not.
- **WSJT-X integration added 2026-11-09 (plan 9).** `wsjtx/ft8nn_sidecar` is `libft8nn` as
  WSJT-X's *external FT8 decoder*: with `WSJTX_FT8_DECODER="<path>/ft8nn_sidecar --model <path>/ft8nn.onnx"` set,
  WSJT-X starts it once and per decode pass sends one compact JSON line (`utc`, `pass` = `nzhsym`, `final`, `disk`,
  `period_start`, and every `dec_data.params` field) followed by `samples * 2` bytes of mono s16le 12 kHz audio;
  we answer one JSON line per decode (`snr`, `dt`, `freq`, `msg`, `ap`) and one `{"seq":N,"done":true}`. WSJT-X
  formats those into `jt9`'s FT8 lines itself, so filtering, ALL.TXT, UDP, PSK Reporter and auto-sequencing are
  unchanged. Only FT8 arrives here (every other mode, Fox and SuperFox stay with WSJT-X's own `jt9`, which also
  takes FT8 back if we exit), so there is nothing to forward, and no shared memory and no Qt in this build - the
  protocol is JSON lines and raw audio on a pipe. Protocol: `doc/ft8-sidecar-protocol.md` in the wsjtx fork
  (commit `9f6f04258`, `Decoder/Ft8Sidecar.cpp`). `wsjtx/README.md` has the install steps and the limits;
  `wsjtx/test_sidecar.sh` (`make -C wsjtx test`, also in CI, 116 s for 2 slots on the M1) drives the whole protocol
  with `wsjtx/fake_wsjtx` and checks 8 things: the protocol path against a plain decode of the same audio, the
  `jt9` column layout of every line WSJT-X would build, `[nfa, nfb]`, the early pass, a re-decode (`samples: 0`),
  a non-JSON line, exit on `quit`, and a missing model. The first attempt, a `jt9` shared-memory shim (`jt9nn`,
  Qt 5 + the 46 MiB `dec_data` segment, so stock WSJT-X would work too), was dropped: the fork has the sidecar
  interface and stock WSJT-X is not a target.
- Co-channel neighbour gate (tag `nn_v3_ccg`, Next item 2 step 1): accepted 2026-11-13 22:40, decodes identical to
  `nn_v3_ccrpc` everywhere; merged to `main` (`77a6373`). Then item 2 step 3's two exact cuts (unfused LayerNorm
  in the onnx, median by selection): `faca3ae`, merged. Then BP early stop (`nn_v3_bps`): the commit after it.
  Rebuild the C library and the sidecar before a live run.
- Last commits (2026-11-13, merged to `main` with the user's OK): the early pass - `b6b3a4d` the Python
  measurements and bench tools (plan 6a), `bc956b9` `ft8nn_decode_early` / `ft8nn_decode_final` in C, the sidecar
  decoding WSJT-X's 11.8 s request, and the tests (Next item 1). Decodes of a plain (non-early) decode are
  unchanged, so `nn_v3_ccrpc` stays the reference tag. Before that: the repeat stage with only competitors a
  station could send (`nn_v3_ccrpc`, plan 12) and its idle C timing (+17% CPU, table at the top). Next: see "Next"
  at the top - win back the CPU, then stream context/repeat decodes with their pass.
- Architecture study finished 2026-11-07 (plan 7.3d): keep the transformer. Its code (`train.py --kind conv|gru`,
  `--teacher`, `model.build`) is merged; models in `runs/{tf,conv,gru,tf_l2,tf_l2kd}_v{1,2}`, scripts `data/tmp/` (gitignored).
- Loop log (finished): `nn_v2_eh` pass, `nn_v2_ob` fail (1 ghost), `nn_v2_og` pass, `nn_v2_p4` pass → run 2
  slot-confirmed 19,550 ≥ 19,500 with unconf 1, noise 0 false: loop stopped. Commits need the user's OK again.
- Portability done 2026-11-08: model in `models/v2`, data in the GitHub LFS repos, benchmark-set commands recovered
  (seeds 1/2/3/9, README; regenerated byte-identical), `CLAUDE.md` holds the working agreements.

## Historical baseline snapshot (2026-11-10, `models/v3`)

Best model: `models/v3/model.pt` (+ `ft8nn.onnx`, training `log.json`), shipped 2026-11-09; `models/v2` stays in git as
its starting point. `runs/` is the gitignored output folder for new training runs (the study models are there,
`runs/v2` = `models/v2`, `runs/rn_real_seed1` = `models/v3`). Recipe: v1 (6000 steps, `--cfg v1`), then v2 =
`train.py --cfg v2 --init runs/v1/model.pt --lr 5e-4 --steps 8000` (about 4 h on the M1 Pro, 74 min on the M4 mini, MPS),
then v3 = 4000 steps from v2 with real noise in half the rows (21 min; README has the commands, plan 7.5 the results). `--kind conv|gru` trains the study's alternatives, `--teacher CKPT` distils from a checkpoint.

Decoder defaults: `decoder.decode_slot`. These are 4 passes with subtraction, 2 fine-sync hypotheses, BP that stops
a run going nowhere (`ldpc.BP_STOP`),
NN metric with classical nsym 1/2/3 fallback (`--also-classical`), OSD order 2 gated on expected errors < 40,
CQ a-priori decoding (expected errors < 44), burst-erasure retry (expected errors < 15) with a wide-window OSD stage
(`osd_er`), OSD on summed BP posteriors after iterations 1–2 (`osd_bp`), ghost filter, candidate search 150–4000 Hz (150–3100 before 2026-11-14; the sidecar searches WSJT-X's [nfa, nfb], clamped to 100–4910 Hz as jt9 does) plus an early-DT track down to −2.5 s, candidate reuse in passes 2–4
(`reuse_df` 62.5 Hz, plan 7.3b), message plausibility rules on every stage's result (plan 7.4),
context a-priori decoding from our own decodes 30/60 s earlier (`bp_cx`/`osd_cx`, expected errors < 48; needs
`context=` in Python, `ft8nn_decode_at` in C; the bench passes it, see plan 7.2c), DT re-centring (`dt_recenter`,
plan 7.1 item 1b), and after the last pass, on the residual, the co-channel retry (`bp_cc`/`osd_cc`/`osd_bp_cc`,
plan 7.1 item 1c) and, with context, the repeat stage (`rp`, plan 12; competitors only messages a station could
send, a CQ-only sender needs ρ ≥ 0.50).

### Results vs WSJT-X jt9 (`-d 3`)

50% decode threshold, DT ≤ 0.5 s, 10 signals per slot:

| set | jt9 | v1 | v2 | **v3 (shipped)** |
|---|---|---|---|---|
| AWGN | −21.31 | −22.20 | −22.37 | **−22.49** |
| moderate fading (0.5 Hz / 1 ms) | −19.40 | −20.12 | −20.12 | **−20.12** |
| disturbed fading (1 Hz / 2 ms) | −19.19 | −19.85 | −20.09 | **−20.16** |
| noise only, 100 slots | – | 0 false | 0 false | **0 false** |

The v3 column is `models/v3` with today's decoder defaults, re-measured 2026-11-10 on the regenerated sets
(seeds 1/2/3; 90% thresholds −21.24 / −17.48 / −18.09, 0 false decodes in all three). The AWGN 50% and 90% numbers
matched the mini's run to the 0.01 dB printed, which confirms the regenerated sets match the ones behind the
older columns. jt9 was not re-run: no WSJT-X on the machine used (8-core M1), so its column is the recorded baseline for
the same sets. Gains vs jt9: AWGN 1.18 dB, moderate 0.72 dB, disturbed 0.97 dB.

Real KiwiSDR recordings (10 stations, 1197 slots, `datasets/ft8-training-data/recordings`, read-only submodule):
**Current default `nn_v3` decodes 17706, jt9 decodes 15729 (+12.6%)** (biased upward: `models/v3` was trained with
these recordings' residual noise; `nn_v2_pl` 17583, +11.8%, is the clean number). 2282 decodes are ours only (2204 name
a callsign jt9 heard at that station); 305 are jt9 only.
History: `nn_v2` 16055 (jt9-only 663) → baseline fix `nn_v2_bm` 16336 (jt9-only 512) → erasure `nn_v2_er` 16443 (jt9-only 466) → fmax 3100 `nn_v2_f31` 16452 (jt9-only 463) → early-DT + osd_er `nn_v2_eh` 16460 (463) → osd_bp `nn_v2_og` 16621 (405) → 4 passes `nn_v2_p4` 16638 (400) → context AP `nn_v2_cy` 17586 (309) → plausibility `nn_v2_pl` 17583 (309) → model v3 `nn_v3` 17706 (305).
08_80m: 3477 (`nn_v3` 3506) vs jt9 3258. AWGN 50% with `nn_v2_og`/`nn_v2_p4`/`nn_v2_cy`/`nn_v2_rs`/`nn_v2_pl`: −22.52 (90%: −21.28; `nn_v2_pl` −21.24); `nn_v3` −22.49 / −21.24.

### Validation set with ground truth (`datasets/ft8-validation-set`, added by the user 2026-11-04)

KiwiSDR recordings plus every PSK Reporter FT8 spot logged at the same time; its `README.md` explains it all.
Run 1 (`recordings/`) = 9 training-set Kiwis on other bands/times; **run 2 (`run2/recordings`) = 9 Kiwis never
used for training** (the honest generalisation test); **run 3 (`run3/recordings`, 2026-11-09) = 12 more unseen Kiwis
at another day and time** (no site shared with training, run 1 or run 2); **run 4 (`run4/recordings`, 2026-11-09
15:00 UTC) = 15 more unseen Kiwis, European afternoon / US morning on the high bands**. 120 slots per station, jt9 baseline in each `decodes.txt`.
**Run 5 (2026-11-14, 16 unseen Kiwis, 200–5400 Hz passband)** is local only so far (`data/collect/2026-11-14-run5/`,
see the search-range section at the top); runs 1–4 stop at 3 kHz.
Its `tools/verify.py` puts each decode's sender into a tier: `slot` (spotted by others in that slot) > `active`
> `repeat` > `unconf`. **`unconf` ≈ false decodes** (jt9: 13 of 27,462 checkable in run 1, 16 of 23,958 in run 2, 17 of 23,139 in run 3, 29 of 37,521 in run 4).
Treat the folder as read-only; our decodes go to `data/val/run{1,2,3,4}/<station>/decodes_<tag>.txt`. Both data
folders are git submodules under `datasets/` (GitHub LFS repos `jasiek/ft8-validation-set`, `jasiek/ft8-training-data`;
`git submodule update --init`, then `tools/datarepo.py unpack`; see `docs/data-collection.md`):

```sh
V=datasets/ft8-validation-set
uv run python bench/run_real.py $V/recordings --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6 --out data/val/run1
uv run python bench/run_real.py $V/run2/recordings --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6 --out data/val/run2
python3 collect/verify.py --decodes data/val/run1 --tag nn_v3 --list
python3 collect/verify.py --recordings $V/run2/recordings --spots $V/run2/pskr_spots.jsonl --decodes data/val/run2 --tag nn_v3 --list
uv run python bench/run_real.py $V/run3/recordings --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6 --out data/val/run3
python3 collect/verify.py --recordings $V/run3/recordings --spots $V/run3/pskr_spots.jsonl --decodes data/val/run3 --tag nn_v3 --list
uv run python bench/run_real.py $V/run4/recordings --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6 --out data/val/run4
python3 collect/verify.py --recordings $V/run4/recordings --spots $V/run4/pskr_spots.jsonl --decodes data/val/run4 --tag nn_v3 --list
```

Scores (vs jt9 baseline, checkable = sender call is spotted-checkable):

| run | decoder | decodes | slot-confirmed | unconf (≈ false) | jt9-only | ours-only (99% callsign-corroborated) |
|---|---|---|---|---|---|---|
| 1 (training sites) | jt9 | 27,730 | 21,492 | 13 | – | – |
| 1 | nn_v2_er | 29,372 (+5.9%) | 22,669 (+5.5%) | 3 | 1543 | 3185 |
| 1 | nn_v2_f31 | 29,497 (+6.4%) | 22,792 (+6.0%) | 3 | | |
| 1 | nn_v2_eh | 29,584 (+6.7%) | 22,852 (+6.3%) | 3 | | |
| 1 | nn_v2_og | 29,929 (+7.9%) | 23,090 (+7.4%) | 3 | | |
| 1 | nn_v2_p4 | 30,116 (+8.6%) | 23,230 (+8.1%) | 3 | | |
| 1 | nn_v2_cy | 31,957 (+15.2%) | 24,449 (+13.8%) | 3 | | |
| 1 | nn_v2_rs | 31,952 (+15.2%) | 24,444 (+13.7%) | 3 | | |
| 1 | nn_v2_pl | 31,951 (+15.2%) | 24,444 (+13.7%) | 2 | | |
| 1 | **nn_v3** | **32,244 (+16.3%)** | **24,660 (+14.7%)** | **1** | | |
| 1 | nn_v3_dtcrp | 34,295 (+23.7%) | 26,299 (+22.4%) | 1 | | |
| 1 | nn_v3_cc | 34,585 (+24.7%) | 26,505 (+23.3%) | 1 | | |
| 1 | nn_v3_ccrpc | 34,727 (+25.2%) | 26,615 (+23.8%) | 1 | | |
| 1 | **nn_v3_f4k** | **34,765 (+25.4%)** | **26,638 (+23.9%)** | **1** | | search to 4000 Hz |
| 2 (unseen sites) | jt9 | 24,291 | 17,993 | 16 | – | – |
| 2 | nn_v2_er | 25,994 (+7.0%) | 19,244 (+7.0%) | 1 | 886 | 2590 |
| 2 | nn_v2_f31 | 26,032 (+7.2%) | 19,281 (+7.2%) | 1 | 850 | |
| 2 | nn_v2_eh | 26,091 (+7.4%) | 19,320 (+7.4%) | 1 | | |
| 2 | nn_v2_og | 26,340 (+8.4%) | 19,480 (+8.3%) | 1 | | |
| 2 | nn_v2_p4 | 26,439 (+8.8%) | 19,550 (+8.7%) | 1 | | |
| 2 | nn_v2_cy | 27,930 (+15.0%) | 20,505 (+14.0%) | 1 | | |
| 2 | nn_v2_rs | 27,929 (+15.0%) | 20,504 (+14.0%) | 1 | | |
| 2 | nn_v2_pl | 27,928 (+15.0%) | 20,504 (+14.0%) | 0 | | |
| 2 | **nn_v3** | **28,198 (+16.1%)** | **20,701 (+15.1%)** | **1** | | |
| 2 | **nn_v3_dtc** | **28,198 (+16.1%)** | **20,701 (+15.1%)** | **1** | | identical to `nn_v3`: the gate never arms here |
| 2 | nn_v3_dtcrp | 29,435 (+21.2%) | 21,646 (+20.3%) | 1 | | |
| 2 | nn_v3_cc | 29,588 (+21.8%) | 21,751 (+20.9%) | 1 | | |
| 2 | nn_v3_ccrpc | 29,691 (+22.2%) | 21,820 (+21.3%) | 1 | | |
| 2 | **nn_v3_f4k** | **29,743 (+22.4%)** | **21,858 (+21.5%)** | **1** | | search to 4000 Hz |
| 3 (unseen sites, other day) | jt9 | 23,524 | 17,888 | 17 | – | – |
| 3 | nn_v2_pl | 26,535 (+12.8%) | 19,982 (+11.7%) | 1 | | |
| 3 | **nn_v3** | **26,688 (+13.5%)** | **20,105 (+12.4%)** | **0** | | |
| 3 | **nn_v3_dtc** † | **26,993 (+14.7%)** | **20,342 (+13.7%)** | **0** | | |
| 3 | nn_v3_dtcrp | 28,206 (+19.9%) | 21,266 (+18.9%) | 1 | | |
| 3 | nn_v3_cc | 28,295 (+20.3%) | 21,324 (+19.2%) | 1 | | |
| 3 | **nn_v3_ccrpc** | **28,418 (+20.8%)** | **21,421 (+19.8%)** | **1** | | |
| 4 (unseen sites, high bands, afternoon) | jt9 | 38,432 | 28,053 | 29 | – | – |
| 4 | **nn_v3** | **45,744 (+19.0%)** | **33,070 (+17.9%)** | **2** | 948 | 8,259 |
| 4 | **nn_v3_dtc** † | **46,248 (+20.3%)** | **33,397 (+19.0%)** | **2** | 727 | 8,542 |
| 4 | nn_v3_dtcrp | 48,433 (+26.0%) | 35,110 (+25.2%) | 2 | | |
| 4 | nn_v3_cc | 48,668 (+26.6%) | 35,249 (+25.7%) | 2 | | |
| 4 | **nn_v3_ccrpc** | **48,999 (+27.5%)** | **35,541 (+26.7%)** | **2** | | |
| **2 + 3 + 4 pooled (unseen)** | jt9 | 86,247 | 63,934 | 62 | – | – |
| **2 + 3 + 4 pooled (unseen)** | **nn_v3** | **100,630 (+16.7%)** | **73,876 (+15.6%)** | **3** | | |
| **2 + 3 + 4 pooled (unseen)** | **nn_v3_dtc** † | **101,439 (+17.6%)** | **74,440 (+16.4%)** | **3** | | |
| **2 + 3 + 4 pooled (unseen)** | nn_v3_dtcrp | 106,074 (+23.0%) | 78,022 (+22.0%) | 4 | | |
| **2 + 3 + 4 pooled (unseen)** | nn_v3_cc | 106,551 (+23.5%) | 78,324 (+22.5%) | 4 | | |
| **2 + 3 + 4 pooled (unseen)** | **nn_v3_ccrpc** | **107,108 (+24.2%)** | **78,782 (+23.2%)** | **4** | | |
| 5 (unseen, audio to 5 kHz; jt9 at 200–4910 Hz) | jt9 | 50,412 | 36,311 | 30 | – | – |
| 5 | **nn_v3_f4k** (C) | **63,428 (+25.8%)** | **45,082 (+24.2%)** | **9** | | at equal range: +24.3% / +22.6%, see the top section |

† `nn_v3_dtc` on runs 3 and 4 = the re-measured drifting receiver (`03_20m`, `08_12m`) plus the other
stations' unchanged `nn_v3` decodes; the gate provably cannot fire on those (replaying it over their
decoded DTs never comes within 0.2 s of the 0.8 s threshold). Run 2 was re-run in full.

The gain is larger on unseen receivers than on training sites, and it holds up against outside spots:
false decodes are below jt9's. **Caveat for `nn_v2_cy`:** a context decode's sender is by construction a station
we decoded 30/60 s earlier, so the spot tiers can't catch a false context decode well; its false-alarm evidence is
the shuffle test and the free-bits plausibility check in plan 7.2c. Odd: jt9-only includes many strong signals (run 1: 289 at ≥ 0 dB, run 2: 114),
e.g. run 2 00_40m `E70A KU2X FN13` at +4…+9 dB missed in 3 slots. Many were above our old 3000 Hz search limit
(fixed by `nn_v2_f31`: run 2 strong jt9-only 114 → 82); the rest are plan step 7.1.

### Reproduce the numbers

```sh
uv run pytest -q                                                    # 26 tests
uv run python bench/run_ours.py data/bench/awgn --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6
uv run python bench/report.py data/bench/awgn --dt-max 0.5
uv run python bench/run_real.py datasets/ft8-training-data/recordings --model models/v3/model.pt --also-classical --tag nn_v3 --workers 6
uv run python bench/run_real.py datasets/ft8-training-data/recordings --compare-only --tag nn_v3
```
`run_real.py` decodes each (station, slot parity) chain in time order so context AP sees the decoder's own earlier
slots; `--no-context` turns that off (per-slot decodes, the `nn_v2_p4` behaviour). `run_ours.py` has no context.

Real decode run is about 20 min with 6 workers (about 4 s/slot/core). The synthetic sets take about 5 min each.
Don't run training and benchmarks at the same time, because memory pressure stalls both.

### Candidate-score baseline fix (2026-11-04)

`find_candidates(base="median")` (default): score baseline = 1.77 × median over all (lag, freq) cells.
The old baseline (`base="max40"`, 40th percentile of per-frequency max) is computed from real signals on crowded bands:
4.29 on 00_40m vs 2.30 on noise, which nearly doubled the effective threshold. 1.77 = old/new ratio on noise and synthetic slots,
so synthetic results are unchanged (AWGN 50% −22.37, 0 false on 100 noise slots).
Example miss it fixes: 00_40m 261104_033130 2795 Hz (raw ratio 4.3, normalised 0.93 < 1.3; decodes by BP when forced).

### What we know about the remaining real-data misses (analysis predates the baseline fix)

These come from `tools/diag_strong_miss.py`. It looked at 45 strong jt9-only decodes (jt9 SNR ≥ −9) in 40 slots:
- 28 had no candidate.
- 16 had a candidate, but the decode failed.
- 1 decodes in the residual.

- The misses cluster on station `00_40m` (Hamburg). There the 2.7–3 kHz region is about 7 dB below the band median.
  The noise level also jumps within a frame, probably from receiver AGC.
  Signals there are real: the matched-tone test passes and the per-symbol tone SNR is 10–50. But our Costas score
  is only about 1.0 at that spot.
- Our noise normalisation is global: one median PSD over 200–3000 Hz (`Baseband.noise_psd`). In quiet
  regions this makes `estimate_snr` give nonsense (−56 dB), and it probably makes the NN input scale wrong too.
- Tried and rejected: per-symbol Costas ratio (`find_candidates(per_symbol=True)`). Real decodes fell to 15808,
  strong-signal misses went from 35 to 254, and AWGN was 0.2 dB worse.
- Not tried: frequency-dependent noise whitening. That means estimating the noise floor per ~50 Hz from the spectrogram
  and normalising both the candidate search and `Baseband.downsample` by the local floor rather than the global one.
- jt9 decodes above 3000 Hz (our old search limit): fixed, default is now 3100 Hz (plan step 7.1).

## Historical initial plan (steps 1–13, 2026-11-04 to 2026-11-12)

1. **ONNX export of the NN — DONE.**
   `uv run python tools/export_onnx.py models/v2/model.pt models/v2/ft8nn.onnx` writes a 3.5 MB graph
   (input `features` (B,79,48) float32 → output `llr` (B,174), dynamic batch, opset 17) and checks it with onnxruntime:
   max |diff| 1.9e-5 on 512 v2-mix samples, 100% sign agreement. `tests/test_onnx.py` covers it.
   `_conv_bl` switches to plain `Conv1d` under `torch.onnx.is_in_onnx_export()` (unfold doesn't export).
   Speed: ORT CPU 0.75 ms/candidate vs torch 0.35 ms (batch 128). Fine for now; try ORT transformer fusion later if needed.
2. **C library `libft8nn` — first version DONE, matches Python exactly.**
   - Code in `c/` (`make -C c` → `c/build/libft8nn.{a,dylib}`, `c/build/ft8nn_cli`). Own C for everything,
     including a mixed-radix 2/3/5 FFT; the only dependency is ONNX Runtime (official release via
     `tools/get_onnxruntime.sh`, plan 7.3c; Homebrew's build is the fallback and 2.3x slower).
     API in `c/include/ft8nn.h`: `ft8nn_open(onnx, n_threads)`, `ft8nn_decode(ctx, audio, n, out, max)`,
     `ft8nn_decode_at(ctx, audio, n, slot_time, out, max)` (same, plus context AP from the context's own decodes
     at slot_time − 30/60 s; call it every slot in time order), `ft8nn_reset_hashes`, `ft8nn_close`.
     `ft8nn_cli` uses `ft8nn_decode_at` when the file name is a `yymmdd_HHMMSS` slot time. One context per thread; the context's hash table learns callsigns.
     `ft8nn_decode` normalises audio to unit std internally (as `bench/run_real.py` does).
   - LDPC tables: `c/src/ldpc_tables.h`, generated by `tools/gen_c_tables.py`.
   - Golden test `tools/golden_c.py` (uses `models/v3/ft8nn.onnx`; compares against tag `nn_v3_rpf` by default;
     `nn_v3_rpf` 2026-11-11: 785/785 + 627/627 real, run 2 02_80m 749/749, AWGN 429/429; `nn_v3`
     2026-11-09: 764/764 + 607/607 real, run 2 02_80m 733/733, AWGN 429/429; before that
     verified with `nn_v2_pl`: 756/756 + 599/599 real (08_80m all 120 slots too), run 2 02_80m 733/733, 430/430 AWGN; the real-data golden
     decodes the slots in order through `ft8nn_decode_at`, so context AP is covered):
     real 00_40m + 08_80m, first 20 slots each: 1231/1231 decodes identical in every output field;
     AWGN 60 files: 418/418 identical payloads.
     `uv run python tools/golden_c.py real <station_dir> --n 20`, `... awgn data/bench/awgn --n 60`.
   - Speed (single core, `FT8NN_PROFILE=1` prints per-pass stage times): about 6.4 s/slot vs Python 4 s.
     Per slot: NN 4.3 s, BP 1.1 s, fine sync 0.5 s, candidates 0.3 s, classical metrics 0.2 s.
     Done so far: `-fcx-limited-range`, BP via expm1/log, split re/im sync grid, per-tone maxima in nsym 2/3
     metrics. All kept output byte-identical (golden test re-run).
     The NN cost is ONNX Runtime's CPU GEMM: 2.4 ms/hypothesis single-thread vs torch 0.82 ms (torch uses
     Accelerate/AMX). Tried, no gain: ORT transformer fusion, static-batch export. CoreML EP: 1.6 ms, partial
     graph support. **User decision 2026-11-04: keep ONNX Runtime.**
   - Possible later speedups (would change results, so need Python + C change and an A/B): BP early stop when
     the unsatisfied-check count stalls (most of the 6000 BP rows per slot are noise running all 30 iterations).
3. **Local noise whitening — replaced by the baseline fix above.** Whitening would not have helped: the Costas
   score is already a local ratio (tone vs median of the other 7 tones), and NN features are normalised by each
   candidate's own median. Remaining 00_40m misses that have a candidate fail at decode with expected errors 28–35
   (fading within the frame, e.g. 261104_031245 1858 Hz: Costas array 0 absent, arrays 1–2 strong).
   Committed as `0a795d0`.
4. **Miss diagnosis after the baseline fix — DONE (2026-11-04).**
   `tools/diag_strong_miss.py models/v2/model.pt nn_v2_bm -9 2000` over all 98 slots with strong jt9-only misses:
   114 misses = 64 FAIL (candidate found, decode fails), 47 NOCAND, 3 OK.
   - 22 of the 64 FAILs are *confident* (NN expected errors 0–11, signals up to +21 dB). Cause: the sender changed
     the message mid-transmission (WSJT-X switches tones at once). Example 08_80m 261104_031300 1331 Hz: OM2WQ sent
     `KC4ES OM2WQ -21` the two slots before; data symbols 7–15 still carry KC4ES, the rest is `RA6HN OM2WQ +00`.
     Result: 15–26 bit errors with |LLR| ≈ 10, the same confidence as the correct bits. BP and OSD can't fix it, and
     rescaling LLRs doesn't help (3/64). The wrong symbols form contiguous bursts (start 7–16, end 53–71, or mid 29–35).
   - The other 42 FAILs have expected errors 13–73 (weak or faded); 47 NOCAND are mostly −9…−4 dB.
5. **Burst-erasure retry — DONE (2026-11-04), default on.**
   `decoder._try_erase`: if the NN metric fails with expected errors < `erase_gate` (15), zero the LLRs of each of
   96 windows of data symbols (widths 6/10/14/18, stride 2) and run BP; the first CRC pass wins. Method `bp_er`
   (C: `FT8NN_BP_ERASE`). Prototype on the 21 confident FAILs: 16 correct, 0 wrong, 58 ms/candidate (Python).
   C: `try_erase` in `c/src/decode.c` (`ERASE_GATE`). Bench flag `--erase-gate` (0 = off).
   A/B vs `nn_v2_bm`: real 16336 → 16443 (+107), jt9-only 512 → 466, AWGN 50% −22.37 unchanged,
   0 false on 998 noise slots. The 111 `bp_er` decodes: 53 also decoded by jt9, 58 ours-only with a jt9-heard
   callsign, 0 uncorroborated.
   Golden C vs Python (tag `nn_v2_er`, first 20 slots): 00_40m 683/683, 08_80m 582/582 identical in every field;
   AWGN 60 files 419/419 identical payloads.
6. **Score `nn_v2_er` on the validation set — DONE (2026-11-04).** Results in the table above: +7.0% decodes and
   +7.0% slot-confirmed on unseen receivers, 1 unconfirmed vs jt9's 16. From now on every decoder change is A/B'd here as well (run 2 is the deciding set),
   because `ours-only corroborated` on the training recordings only checks the callsign, not that the station sent it.
7. **Next, ranked:**
   1. **Strong jt9-only misses on the validation set.**
      - **fmax 3100 — DONE (2026-11-04).** Run 1 had 289 strong (≥ 0 dB) jt9-only misses, 119 above 2990 Hz; run 2 had
        114, 33 above. jt9 decodes up to f0 = 3052 Hz; our search stopped at 3000. Now `frontend.find_candidates(fmax=3100)`,
        bench `--fmax 3100`, C `FMAX` in `c/src/decode.c` (the noise-estimate band 200–3000 Hz is unchanged).
        A/B `nn_v2_er` → `nn_v2_f31`: run 2 25,994 → 26,032 decodes, slot-confirmed 19,244 → 19,281, unconf 1 → 1,
        jt9-only 886 → 850 (strong 114 → 82); run 1 29,372 → 29,497, slot-confirmed 22,669 → 22,792, unconf 3 → 3;
        training recordings 16,443 → 16,452 (jt9-only 466 → 463); AWGN 50% −22.37 unchanged; noise 0 false / 998.
        Golden C vs Python (`nn_v2_f31`): 00_40m 684/684, 08_80m 582/582 all fields; AWGN 419/419.
      - **Next: diagnose the remaining strong misses on run 2** (82 at ≥ 0 dB):
        `uv run python tools/diag_strong_miss.py models/v2/model.pt nn_v2_f31 0 2000 --root $V/run2/recordings --out data/val/run2`
        (script takes `--root`, `--out`, `--max-snr`). Sort into NOCAND / FAIL (by expected errors) / OK, as in step 4.
      - **Diagnosis run 2 (2026-11-04):** 80 strong misses in 68 slots = 47 NOCAND, 32 FAIL, 1 OK.
        **19 of the 47 NOCAND have DT −2.2…−2.3 s** (station SO3O and partners, clock ≈ 2.3 s early, seen on 3 Kiwis).
        Our search starts at `dtmin` −1.5; jt9 searches to −2.5. Spot check with `dtmin=-2.5`: 4/4 test slots decode
        with plain BP. **Plain `dtmin=-2.5` (tag `nn_v2_dt25`) fails the A/B:** run 2 26,032 → 25,988 decodes,
        slot-confirmed 19,281 → 19,249, unconf 1 → 2 (+56 decodes at DT < −1.5, ~100 lost elsewhere: edge lags,
        where only 2 Costas arrays are in the slot, spike and steal the main lag tracks; noise 0 false).
        **Replacement: separate early-DT track** (`find_candidates(early_dt=-2.5, early_min=3.0)`, uncommitted):
        main search unchanged (verified: identical candidate list), plus per frequency the best lag in [−2.5, −1.5),
        kept if it is a frequency peak, ≥ 3.0, and beats every main lag at that frequency (strong on-time signals
        also score high at early lags). Appended after the 600 budget. ~35 extra candidates per real slot, 0 on noise.
        C ported (`EARLY_DT`, `EARLY_MIN` in `c/src/decode.c`; candidate buffer now MAX_CAND + nf).
        **A/B `nn_v2_et` (early track only): passes.** Run 2 26,032 → 26,061 decodes, slot-confirmed 19,281 → 19,304,
        unconf 1 → 1, 46 decodes at DT < −1.5; noise 0 false.
      - **A/B `nn_v2_eo` (early track + osd_er): fails.** 26,095 decodes, slot 19,320, but unconf 1 → 2 and 31 osd_er
        decodes of which 4 are garbage (`<5:…>`, `<6:…>`, `U+LVARAJ CD?C`, `4Q9OIV LQ7Q H R LL46`); 14 slot-confirmed,
        13 active. Distance/expected errors don't separate them. **All 4 garbage sit within 1 Hz of a real decode in
        the same slot at a DT 1.2–2.6 s away; none of the 27 real ones does** → time-shifted ghosts of strong signals
        (wrong lag, NN confidently reads the real tones in the wrong places, OSD fits a CRC-valid random message).
      - **Ghost filter** (`decoder.GHOST_DF/GHOST_DDT` = 3 Hz / 0.5 s, C same names): at the end of each pass, drop an
        osd_er decode if another decode (earlier pass, or this pass and not osd_er) is that close in frequency and
        that far in DT. bp_er left alone (its neighbour cases are real, e.g. `AP5ARS EA3FCQ 73` also decoded by jt9).
        **A/B `nn_v2_eg` (early + osd_er + ghost filter): passes.** Run 2 26,061 (`nn_v2_et`) → 26,091 decodes,
        slot-confirmed 19,304 → 19,320, unconf 1 → 1 (the same old `CQ 0V1YXG GG88`), noise 0 false / 998.
        osd_er decodes 31 → 27: exactly the 4 ghosts removed, all 27 left are plausible messages
        (e.g. `CQ F4CTJ JN09` on two Kiwis, `SP3JHZ CT3HQ RR73` on two Kiwis).
        The 32 FAILs: expected errors mostly 20–45 (weak/faded, plan item 7.2); 2 at E=2 are mid-transmission
        message changes with bursts wider than the 18-symbol BP erasure windows: 02_80m 223430 `CQ F4CTJ JN09` (data
        symbols 35–57 wrong) and 08_80m 223530 `K0VM CT3HQ -15` (3–28, plus stray errors). BP fails at every width
        20–30 (too many erasures). **OSD-0 on the erased window works** for F4CTJ: window (34,58) → correct, distance 0.0.
      - **Wide-window OSD erasure stage (`osd_er`)** (A/B'd as `nn_v2_eo` above, kept with the ghost filter as `nn_v2_eg`).
        `decoder._try_erase(llr, osd_dmax)`: after the BP windows fail, OSD-0 on 57 windows of width 20/22/24
        (`ERASE_OSD_WINDOWS`); smallest-distance CRC pass wins if distance < `erase_osd_dmax` (3.0). ≤ 24 symbols
        erased keeps ≥ 102 bits, so ≥ 11 parity bits + CRC-14 still check the result. 0.8 ms per window (Python).
        Bench flag `--erase-osd-dmax` (0 = off). End-to-end: F4CTJ decodes, nothing else in the 2 slots changes.
        C ported: `try_erase` in `c/src/decode.c` (`ERASE_OSD_DMAX`), method enum `FT8NN_OSD_ERASE = 5`, CLI name `osd_er`.
      - **`nn_v2_eh` — DONE (2026-11-05, Mac mini).** Early-DT track + `osd_er` + two fixes after `nn_v2_eg` produced 3
        garbage decodes on run 1: (1) early-DT candidates get only BP, OSD and `bp_ap` (no OSD under a-priori bits, no
        erasure stages; `Candidate.early`, C `candidate.early`); (2) `decoder._is_ghost` (C `is_ghost`) replaces the
        3 Hz / 0.5 s ghost rule: drop an `osd_er` decode whose data tones equal a neighbour's (within 50 Hz) tones
        shifted by whole symbols and whole tones on ≥ 40% of ≥ 20 comparable symbols (offline: flags all 6 known ghosts,
        none of 82 real `osd_er` decodes). Results vs `nn_v2_f31`: run 2 26,032 → 26,091 decodes, slot-confirmed
        19,281 → 19,320, unconf 1 → 1; run 1 29,497 → 29,584, slot 22,792 → 22,852, unconf 3 → 3; training recordings
        16,452 → 16,460 (jt9-only 463); AWGN 50% −22.37; noise 0 false / 998. Golden C vs Python: 00_40m 685/685,
        08_80m 583/583, run 2 02_80m 720/720 all fields; AWGN 419/419.
        **C bug found on the way:** `decode_pass` freed the candidate list before the decode loop reads `cands[ci].early`
        (use after free). On the M1 the stale memory happened to hold the right values; on the mini under load the AWGN
        golden test lost 2–6 `osd_ap0` decodes (non-deterministically). Fixed; `validate_full.sh` now runs the golden
        tests with `MallocScribble=1 MallocPreScribble=1`, which makes such reads fail reliably.
        Some jt9-only "strong" decodes look like jt9 false decodes (`HYZDB82E2JV <...> RR73`, `GE2EDD 5Y4KKW GP53`).
   1b. **DT re-centring for receivers whose clock or stream is off (`dt_recenter`) - DONE 2026-11-10 as `nn_v3_dtc`.**
      Miss profile of validation run 4 with `nn_v3` (948 jt9-only decodes, scratch `miss_profile.py`): **214 sit at
      DT < -1.5 s and 203 of those come from one receiver**, `08_12m` (n9azz), whose KiwiSDR stream slips about
      2.3 s over the 30 min recording - its per-slot median DT walks from +0.2 (first slot) to -2.1 (last), while the
      spread *within* a slot stays ~0.3 s. 37% of that station's jt9 decodes are below -1.5 s, where our main search
      does not go: the window is DT [-1.5, 2.5] plus the restricted early-DT track (plain BP/OSD only, score >= 3.0,
      must beat every main lag). Run 3's `03_20m` is the same pathology (42% of its decodes below -1.5 s, slot median
      down to -2.6); no other receiver in runs 1-4 or the training set drifts (per-slot median |DT| <= 0.5 s).
      This is a candidate-*search* problem, not a metric one: `fine_sync2` cuts the NN's input window relative to each
      candidate's own (f0, dt), so a signal at DT -2.1 s looks identical to one at +0.2 s once the search finds its lag.
      Change: `decoder.decode_slot(dt_recenter=0.8)` takes the median DT of the decodes already in hand - this slot's
      plus the context's from 30/60 s earlier, >= `DT_RECENTER_MIN` 6 of them, clamped to `DT_RECENTER_MAX` 2.5 s and
      snapped to the 40 ms lag grid - and, when it is 0.8 s or more from 0, shifts the whole candidate window by it
      (`frontend.find_candidates(dt_shift=)`: main range, typical-DT track and early band move together, in whole
      spectrogram frames, so with `dt_shift=0` the code is bit-identical to before). The estimate comes from
      CRC-checked decodes, not from the sync score, because senders' own clocks scatter only a few tenths of a second
      while the receiver's offset is common to every signal in the slot. (Score-based estimators were tried first and
      abandoned: a max over ~180 lags inflates noise, and row-normalised lag profiles pick edge lags, where fewer
      Costas terms are in the slot - they put the run-4 station at +2.16 s when the truth was -2.10 s.)
      C: `DT_RECENTER*` and `dt_recenter_shift` in `c/src/decode.c`, `dt_shift` in `find_candidates`
      (`c/src/frontend.c`); the tried table grew to lags -160..159 frames so candidate reuse still applies when the
      window is shifted. Bench flag `--dt-recenter` (0 = off). Tests: `tests/test_recenter.py` (gate/clamp/snap, early
      candidate becomes an ordinary one, and a slot at DT -2.9 s that the window does not reach at all: 0 of 4 decoded
      before, 4 with).
      **Inert where it is not needed:** replaying the gate over every station of runs 1-3 (jt9's own DTs) and over
      run 4's saved `nn_v3` decodes, it fires only on those two receivers (23 of 36 scorable run-3 slots, 81 of 119
      run-4 slots) and on no other station - run 1 and run 2 never come within 0.2 s of it. Synthetic sets: 1 slot of
      300 reaches |median| 0.82 s, and every synthetic signal (DT in [-0.4, 1.0]) stays inside the shifted window.
      Noise-only slots have no decodes, so the gate cannot fire there.
      **Results (2026-11-10), the two drifting receivers, 119 slots each, scored against PSK Reporter spots:**
      run 4 `08_12m` 3,643 -> **4,147** decodes (jt9 3,359; ours/jt9 1.085 -> **1.235**), slot-confirmed 2,428 -> 2,755,
      active-only 1,138 -> 1,315, unconf 0 -> 0, jt9-only 283 -> **62**; run 3 `03_20m` 339 -> **644** (jt9 318;
      1.066 -> **2.025**), slot-confirmed 235 -> 472, active 101 -> 169, unconf 0 -> 0, jt9-only 38 -> **18**, and the
      slot-confirmed share of checkable decodes rises 69.9% -> 73.6%. Run totals: run 3 26,688 -> 26,993 decodes
      (+13.5% -> **+14.7%** vs jt9), slot-confirmed 20,105 -> 20,342; run 4 45,744 -> 46,248 (+19.0% -> **+20.3%**),
      slot-confirmed 33,070 -> 33,397, jt9-only 948 -> **727**. Note `run_real.py`'s `corrob.` column *falls* on run 3
      (97% -> 89%): it only asks whether jt9 heard the same callsign on the same receiver, so it understates a decoder
      that finds stations jt9 misses entirely - the spot tiers (100.0% confirmed, 0 unconf) are the real check.
      **`tools/ab_run2.sh nn_v3_dtc`:** run 2 28,198 decodes / 20,701 slot-confirmed / 1 unconf - *identical* to
      `nn_v3`, because none of run 2's nine receivers has a clock far enough off to arm the gate; noise 0 false / 998.
      The written A/B rule (run-2 decodes and slot-confirmed must rise) cannot be met by a change that is inert on
      run 2, so it stands here as a no-regression check and the gain is carried by runs 3-4.
      **`tools/validate_full.sh nn_v3_dtc` (23:15-01:34, 2 h 19 min): PASS, and bit-identical to `nn_v3`
      everywhere the gate cannot arm** - which is every set in this suite, so it is a pure no-regression result.
      Validation run 1: 32,244 decodes / 24,660 slot-confirmed / 1 unconf (`CQ KR9ZUC/R AO63`, the same one as
      `nn_v3`), 100.0% confirmed on all nine receivers, every figure unchanged. Training recordings: 17,706
      decodes, jt9-only 305 - unchanged. AWGN: identical row by row, 50% -22.49 dB, 90% -21.24 dB, 0 false
      decodes at every SNR. Golden C vs Python under `MallocScribble=1 MallocPreScribble=1`: 00_40m 764/764
      all fields equal, 08_80m 607/607, run2 02_80m 733/733, awgn 429/429 - four PASS (the one place the port
      had to be checked hard, since it threads `dt_shift` through `find_candidates` and doubles the `tried`
      table). `pmset -g log`: no Sleep, no DarkWake; `caffeinate` held the machine awake for the full run.
      Tooling, found on the way: `ab_run2.sh` and `validate_full.sh` call bare `uv`, which the asdf shim could not
      resolve in a worktree ("No version is set for command uv"), and `set -euo pipefail` made that a silent abort.
      `.tool-versions` now pins `uv 0.13.7` alongside `python 3.12.14` (`uv lock --check` clean and
      `uv sync --dry-run` "would make no changes", so the pinned 0.13.7 leaves the locked environment untouched).
   1c. **Co-channel collisions: the strong signal's subtraction destroys the weak one's sync - DONE 2026-11-12 as
      the co-channel retry, tag `nn_v3_cc` (the shipped default; Python + C, golden PASS).** Diagnosis first
      (2026-11-11), then the stage (below the diagnosis). With 1b in, the remaining jt9-only decodes were re-profiled from scratch.
      **They are real, not jt9 false decodes.** Re-emitting each station's jt9-only decodes as their own decode
      file and running `collect/verify.py` over it: run 1 1,027 misses = 788 slot-confirmed / 199 active / 3
      repeat / 14 unconf, run 2 583 = 419 / 126 / 0 / 16, run 4 727 = 493 / 174 / 0 / 29. So 96-98% are
      genuine signals we miss. The suspect remainder (59 pooled) is jt9's own false-decode rate concentrated in
      this subset - 1.4-4.2% here against ~0.05% over all jt9 decodes, a 30-90x enrichment, with the expected
      look (`GE2EDD 5Y4KKW GP53` at +9, `SK5OCT R4MRJ R KI00` at +20, `CQ XO7FYG EA52`). **This retires the old
      note that many strong jt9-only decodes are jt9 false decodes:** run 1's 128 strong (>= 0 dB) misses are
      83 slot-confirmed + 43 active + 2 n/a and **0 unconfirmed**. They are ours to find.
      **Stage breakdown** (`tools/diag_strong_miss.py models/v3/model.pt nn_v3_dtc 0 2000 --root $V/recordings
      --out data/val/run1`, 99 slots, 90 s): 120 strong misses = **74 NOCAND, 44 FAIL, 2 OK**. Not a budget
      problem: re-searching each NOCAND cell with `min_score=0.6, lag_excl=0, max_cand=4000` recovers only 5 of
      74; for 66 the Costas score at the target cell is at noise level. The 44 FAILs are the known weak/faded
      population (E 13-40: 22, E > 40: 16, plan 7.2).
      **The mechanism, for the 18 NOCAND that have a decode of ours within 10 Hz / 0.4 s:** two stations in the
      same slot within a few Hz at the same DT. Every FT8 signal carries the *same* three Costas arrays, so
      theirs overlap coherently and the pair occupies one candidate cell (spectrogram bins are 3.125 Hz). We
      take the cell, decode the stronger, subtract it - and because the amplitude was fitted to the *sum*, the
      subtraction takes the weaker signal's sync with it. Its data symbols encode a different message, so those
      survive. Worked example, `02_40m` 1700-1703 Hz, W1TC at +24/+25/+19 over AD8RW at +13/+14/+12, all at
      DT +0.1: we get W1TC, jt9 gets both; in the residual no candidate exists within 6 Hz / 0.3 s at any
      threshold. **Forcing a hypothesis at the cell we just subtracted from, with no sync score consulted** (a
      df grid +-7 Hz / 0.5 Hz on the subtracted decode's own f0, dt +- 6 baseband samples, straight into the NN
      + LDPC) recovers `EA3CCI AD8RW EN80` in all three slots at E = 18.6 / 3.4 / 9.5.
      **Class size** (jt9-only miss with a decode of ours within 10 Hz / 0.4 s, all SNRs): run 1 179 of 1,027
      (17.4%), run 2 112 of 583 (19.2%), run 4 111 of 727 (15.3%) - about 400 pooled, 90-96% spot-confirmed.
      **The stage (`decoder._cochannel_stage`, C `cochannel_stage`; methods `bp_cc` / `osd_cc` / `osd_bp_cc`,
      `FT8NN_BP_CC` = 10 / `FT8NN_OSD_CC` = 11 / `FT8NN_OSD_BP_CC` = 12).** After the last pass, on the residual
      (every decode subtracted), at every decode's own cell: a **data-symbol sync** search
      (`frontend.data_sync`, C `data_sync`) over df +-8 Hz x dt +-50 baseband samples (+-0.25 s) on a 0.5 Hz x
      2-sample grid - per data symbol the strongest of the 8 tone powers minus the stronger of the two tones
      just outside the band (-1 and 8), summed over the 58 data symbols, over the summed mean in-band power. The
      out-of-band term is what makes it work: without it every signal scores almost the same at +-6.25 Hz (7 of
      its 8 tones), and those aliases filled the top peaks (run-1 class recoveries 41 -> 42 with half the
      hypotheses once removed). Then the 2 best local maxima within +-24 samples and the best one beyond, each
      scoring >= 3.0, go to the NN as 3 x 3 hypotheses (+-0.4 Hz, +-1 sample); NN metric -> BP -> OSD-2
      (expected errors < 40, hard errors <= 40) -> OSD on BP sums; plausibility rules; in order, one decode
      per peak, and a payload already decoded or a ghost (`_is_ghost`) of any decode in the slot is skipped.
      Stage decodes are subtracted, then the repeat stage runs. Run before the repeat stage, so a station both
      would find is decoded with a CRC check rather than tested (151 of the 552 on runs 2-4 replaced `rp`
      decodes). C: the grid search per cell and the per-hypothesis decoding run on the thread pool, then a
      serial merge in Python's order; `data_sync` is a sliding 32-sample DFT over the ~1,080 window starts
      (restarted from the direct sum every 64 samples), ~2 M operations per cell instead of 36 M direct; the
      last pass is now always subtracted (it was only with context); stage decodes go out in the stream's
      `pass = -1` batch. Bench flag `--cochannel NEAR,FAR,DF,NEAR_DT,FAR_DT,MIN` (default `2,1,8,24,50,3`,
      `off` disables it).
      **Choosing it (validation run 1 and the training recordings only; scratch scripts `cc_*.py`).** Offline
      emulation: subtract a slot's saved `nn_v3_dtcrp` decodes, run the stage at every cell. On the run-1 class
      (146 jt9-only decodes within 10 Hz / 0.4 s of ours, 179 before the repeat stage took some): the earlier
      hand-test grid (+-7 Hz / +-30 ms, 377 hypotheses per cell) 42, a brute grid +-8 Hz / +-80 ms (561) 69,
      Costas fine sync on the residual 31, data sync without the out-of-band term 41-43, with it and a 3 x 3
      refinement (18 per cell) 67, and with the far band (+-0.25 s) **72**. The far band came from the runs 2-4
      geometry of the other fork's miss profile (ΔDT p75 0.19 s, p90 0.28 s; a +-0.125 s window reached only
      53% of that class) and was chosen on run 1: one +-0.25 s window with 2 peaks lost 6 near recoveries to far
      peaks while gaining 7 far ones, two zones kept both. ±10 Hz gained nothing.
      Run 1, all 34,295 cells: **+253 decodes = 174 slot-confirmed, 74 active, 0 unconfirmed, 5 unscorable**
      (DXpedition/hashed formats), 14.7 NN hypotheses per cell. Training recordings: +50 decodes, 49 with a
      callsign jt9 heard at that receiver (the other, `N9AOT KN4WJY -18`, plausible but unconfirmed), 1 ghost
      filtered. **Noise:** the cells of 1,000 busy real slots forced onto noise-only audio (43,474 cells): best
      data-sync score <= 2.77, so no hypothesis reaches the NN; with no score limit at all 1,173,798 NN
      hypotheses and **0 false decodes**. AWGN: identical (no co-channel pairs in synthetic slots).
      **A/B `nn_v3_cc` (runs 2-4, user-approved run 2026-11-12, scored against `nn_v3_dtcrp`):**

      | run | `nn_v3_dtcrp` | `nn_v3_cc` | change |
      |---|---|---|---|
      | noise (998 signals) | 0 false | 0 false | - |
      | 2 | 29,435 / 21,646 / 1 | 29,588 / 21,751 / 1 | +153 / +105 |
      | 3 | 28,206 / 21,266 / 1 | 28,295 / 21,324 / 1 | +89 / +58 |
      | 4 | 48,433 / 35,110 / 2 | 48,668 / 35,249 / 2 | +235 / +139 |
      | **pooled** | 106,074 / 78,022 / 4 | **106,551 / 78,324 / 4** | **+477 / +302** |

      Unconfirmed: the same four as before. The stage made 552 decodes = 356 slot-confirmed, 181 active, 0
      unconfirmed, 15 unscorable (mostly the special-event LZ80RKVT's hashed messages). 552 -> +477: 151 replace
      `rp` decodes of the same message, +79 more come from other stages in later slots (stage decodes become
      context), 3 `rp` decodes were lost (`JA9BFN AC2Y FN03` slot-confirmed, two active). Against the
      references: 249 agree with jt9/JTDX/deep JTDX decoding the same sender in that slot, 18 differ only in
      hash formatting or are LZ80RKVT's several streams, 2 conflict with JTDX's CRC-less `^` stage only
      (`9Y4C KX4TE R+23` vs `R-01`, `5B4AMX W2BDM -14` vs `PE2K W2BDM -14`; jt9 decoded neither), 283 have
      no reference decode. Doubtful: `FN3EPRKOCCN <...> 73` (run 2, an `i3=4` non-standard call no rule can
      tell from a real one; plan 7.4). Of the stage's new (slot, sender) pairs 101 are on the other fork's
      list of reference-only slot-confirmed misses (68 inside its 130-decode "forced at the true spot" bound),
      282 are signals no reference decoded as a slot-confirmed miss. Wall times (shaky: the other fork ran
      Python jobs, and run 2 met a burst of macOS background work after the wake): run 2 49:48, run 3 44:58,
      run 4 53:44 vs `nn_v3_rpf` 38.7 / 38.7 / 52.9 min; Python CPU on 36 sample slots +3.3%, NN hypotheses
      +18.8% (436 per slot at 29 decodes).
      **C port:** golden C == Python under MallocScribble, run 2 02_80m 753/753 all fields at 1 thread and at 4
      threads streaming (3 stage decodes among them, `FN3EPRKOCCN` included); `tools/ci_smoke.py` 51/51 (51, not
      57: plan 7.4); `wsjtx/test_sidecar.sh` all 8 checks.
      **`tools/validate_full.sh nn_v3_cc` (2026-11-12 11:09:38-13:29:16, 2 h 20 min with 8 workers while the other
      fork ran 8 Python workers too; no Sleep/DarkWake after the full wake at 07:48:18): PASS.** Run 1 34,295 /
      26,299 / 1 -> **34,585 / 26,505 / 1** (+290 / +206; the same unconfirmed `CQ KR9ZUC/R AO63`); the stage made
      322 decodes there = 227 slot-confirmed, 88 active, 1 repeat, 6 unscorable, 0 unconfirmed; at payload level
      294 gained, 4 lost (3 slot-confirmed: `CQ SV3AUW KM17` and `KG4OLE IW9FRA JM68` from `rp`, `D44PX SV1AZL
      KM17` from `osd`). Training recordings 18,489 -> 18,563 decodes, jt9-only 209 -> 197, corroborated 97%. AWGN
      identical row by row (50% -22.49, 90% -21.24, 0 false). Golden 00_40m 807/807, 08_80m 627/627, run 2 02_80m
      753/753 all fields, AWGN 429/429. Step times: run 1 75 min, training 58, AWGN 2, build + golden 5.

   2. **Deeper OSD for expected-error 13–40 FAILs: OSD on summed BP posteriors (`osd_bp`) — DONE as `nn_v2_og`.**
      WSJT-X's decode174_91 keeps the running sum of BP posteriors after the first iterations (zsave) and runs OSD on
      those too; we ran OSD on the NN LLRs only. Prototype (scratch script, 2026-11-05): on run 2, for every hypothesis
      the `nn_v2_f31` decoder left undecoded (expected errors < 40, BP and OSD failed), OSD-2 on the sums after
      iterations 1, 2, 3: 285 new decodes, 57 of them exactly jt9-only messages, none contradicting jt9.
      Scored against spots: 281 checkable = 178 slot, 101 active, 1 unconf (`IT4AGC F40UUB KI04`, snapshot 3, 38 hard
      errors). With the usual hard-error limit (≤ 40 vs the NN LLRs) and snapshots 1–2 only: 243 = 154 slot, 88 active,
      0 unconf. 0 hypotheses reach the stage on noise-only slots (all have expected errors ≥ 40).
      Implementation: `ldpc.bp_posterior_sums`, `decoder._try_osd_bp` (after plain OSD fails, NN metric only, not for
      early-DT candidates), bench flag `--osd-snaps` (0 = off); C `bp_posterior_sums`, `try_osd_bp`, `OSD_SNAPS`,
      method `FT8NN_OSD_BP = 6` / `osd_bp`.
      **A/B `nn_v2_ob`: fails by one decode.** Run 2 26,091 → 26,341 decodes, slot-confirmed 19,320 → 19,480,
      noise 0 false, but unconf 1 → 2: `0J4SMG/R TS6KAQ/R R AO20` (osd_bp, 1415.0 Hz DT 2.03), a ghost of
      `WA4GBT JA8ZO R-07` (−1.5 dB, 1416.6 Hz, DT 0.10: 12 symbols earlier). 512 osd_bp decodes in all.
      Fix: the `_is_ghost` filter now also checks osd_bp (`GHOST_PRONE`, C `ghost_prone`); offline it flags exactly
      that 1 of the 512.
      **`nn_v2_og` (osd_bp + ghost filter on osd_bp) — DONE, all checks pass.** Run 2 26,091 → 26,340 decodes,
      slot-confirmed 19,320 → 19,480, unconf 1 → 1 (`CQ 0V1YXG GG88`, the same one as before); run 1 29,584 → 29,929,
      slot 22,852 → 23,090, unconf 3 → 3; training recordings 16,460 → 16,621, jt9-only 463 → 405; AWGN 50%
      −22.37 → −22.52 dB (90% −21.10 → −21.28); noise 0 false / 998. osd_bp decodes: 511 run 2, 703 run 1.
      Golden C vs Python: 00_40m 698/698, 08_80m 587/587, run 2 02_80m 724/724 all fields; AWGN 430/430.
      Later: more AP types; training with slow (seconds) signal fades.
   2b. **A 4th subtraction pass — DONE as `nn_v2_p4`.** Prototype (2026-11-05, scratch `proto_maxcand.py`): on run 2,
      subtract all `nn_v2_eh` decodes, take up to 1500 candidates of the residual and decode with plain BP + OSD
      (NN metric): 180 new messages (58 exactly jt9-only), checkable 173 = 106 slot, 67 active, 0 unconf.
      Only 10 of them sit at candidate rank ≥ 600, so raising `max_cand` is not worth it (busy receivers have 580–660
      candidates per pass, so the cap does bind, but what lies beyond it rarely decodes). The other 170 are what a
      4th pass would see: `decode_slot(passes=3)` stops before the residual is exhausted.
      Change: `decode_slot(passes=4)` default, bench flag `--passes`, C `PASSES 4`. **`nn_v2_p4` vs `nn_v2_og`:** run 2
      26,340 → 26,439 decodes, slot-confirmed 19,480 → 19,550, unconf 1 → 1; run 1 29,929 → 30,116, slot 23,090 →
      23,230, unconf 3 → 3; training 16,621 → 16,638 (jt9-only 405 → 400); AWGN 50% −22.52 (unchanged); noise 0 false.
      Smaller than the prototype's +106 slot because `osd_bp` already took part of that residual. Golden C vs Python:
      00_40m 698/698, 08_80m 588/588, run 2 02_80m 725/725 all fields; AWGN 430/430.
   2c. **Context a-priori decoding (`bp_cx`/`osd_cx`) — DONE as `nn_v2_cy`.** In a QSO the
      next message from a station usually repeats known fields: the same two calls (`K1ABC W9XYZ` + a new report)
      or at least the same sender. We take every standard message (i3 = 1/2) we decoded 30 s and 60 s earlier within
      10 Hz (`CTX_DF`) and 0.5 s DT (`CTX_DDT`) of the hypothesis and pin either the pair (bits 0–57 + i3, 61 bits)
      or the sender (bits 29–57 + i3, 32 bits) at 1.01·max|LLR|, then BP, else OSD-2; the result must keep the pinned
      bits and pass CRC. Gate: expected errors < 48 (`CTX_GATE`), NN metric only, not early-DT, tried after
      OSD/osd_bp and before CQ AP. One message per sender per slot (`_drop_ctx_dupes`): a context decode is dropped
      when a normal decode or an earlier context decode in the slot has the same sender.
      Prototype on run 2: +1,117 new decodes (bound). **Shuffle test:** the same with context taken from the wrong
      station/time: 0 decodes from 211,315 tries, so a pattern alone doesn't force a CRC-valid codeword.
      Two false decodes found and fixed on the way: `OK1VKP KN4TYK QJ11` (a second hypothesis 0.65 s off a signal
      decoded normally in the same slot → one message per sender) and `9R2NKT NI8T R IC50` ×2 (DT 2.36 vs 0.13:
      a late copy of a strong neighbour that then fed itself as context → `CTX_DDT`; same-sender |ΔDT| 30/60 s later
      is p90 0.05 s, p99 0.49 s on run 2).
      **Plausibility check** (scratch `cx_check.py`): the unpinned bits of a false decode are random and then almost
      always (98.9%) unpack as a grid, while real ones carry reports/RRR/RR73/73 or the sender's known grid.
      Run 2: 2,371 cx decodes (1,481 bp_cx, 890 osd_cx) = 1,537 known grid, 828 report/RRR/RR73/73, 6 new grid that
      fits the call's country. Run 1: 2,789 = 1,797 known grid, 988 report-type, 4 new fitting grid (UA6YW LN04,
      IW3HXR JN55, each in 2 slots).
      **`nn_v2_cy` vs `nn_v2_p4`:** run 2 26,439 → 27,930 decodes, slot-confirmed 19,550 → 20,505, unconf 1 → 1
      (`CQ 0V1YXG GG88`, the same); run 1 30,116 → 31,957, slot 23,230 → 24,449, unconf 3 → 3 (none context:
      `K11BNB` dropped out, `ZT5SRQ/R UW3THX IM59` osd_er came in through a changed residual); training recordings
      16,638 → 17,586, jt9-only 400 → 309; AWGN 50% −22.52 (unchanged; no context there); noise 0 false / 998
      (no context there either, so not a test of this stage). Golden C vs Python: 00_40m 756/756, 08_80m 600/600,
      run 2 02_80m 733/733 all fields (incl. cx decodes); AWGN 430/430.
   3. **Clean C timing — DONE (2026-11-06, Mac mini M4, `nn_v2_cy`).** `ft8nn_cli --time` prints per-slot decode
      wall time to stderr. Scratch script runs the CLI strictly one after another under `caffeinate -dims`.
      **Pitfall:** the first attempt ran while the mini was asleep in "dark wake" (no full wake since the night):
      heavy CPU there triggers `Dark Wake Thermal Emergency` sleep, giving 450–550 s "slots" and inflated CPU time
      too. `caffeinate -i` alone doesn't prevent that; check `pmset -g log` for Sleep/DarkWake during any timing run.
      Clean numbers (s per slot, wall; no sleep events in the log):

      | set | dec/slot | 1 thread mean / max (> 15 s) | 2 threads mean / max | 4 threads mean / max |
      |---|---|---|---|---|
      | validation run 1 01_40m, first 40 slots | 47.6 | 15.76 / 17.08 (37 of 40) | 11.38 / 12.12 | 9.57 / 10.98 |
      | training 00_40m, first 40 slots | 36.9 | 12.26 / 15.58 (5 of 40) | 8.86 / 11.26 | 7.30 / 9.37 |
      | training, first 20 slots of each of 10 stations | 0.6–38 | 6.00 / 16.98 (10 of 200) | – | – |

      Peak RSS 330–580 MB per context. Threads only speed up ONNX Runtime: 4 threads give 1.6×, not 4×.
      Profile of 6 busy 01_40m slots (1 thread, 15.6 s): NN 10.9 s (70%), BP/OSD incl. context AP 2.6 s, fine sync
      1.1 s, candidates 0.5 s, classical 0.3 s; **each of the 4 passes costs the same ~3.9 s** (≈ 1,200 hypotheses
      each), while passes 3–4 add only 0–6 decodes. So one core no longer keeps up on the busiest bands; 2 cores do.
      **Next speedup (exact, no result change if done right):** in passes 2–4 most candidates lie in time-frequency
      regions that no subtraction touched, so their features and NN LLRs are the same as in the pass before; cache
      them and run the NN only on hypotheses that overlap a subtracted signal or are new. Needs a check that the
      candidate search and fine sync give the same hypotheses there (candidate baseline is a local median).
   3b. **Candidate reuse in passes 2–4 — DONE as `nn_v2_rs`.** Not bit-exact, because the
      candidate baseline (median over the whole band), the noise PSD and subtraction leakage are slot-wide. So
      instead of caching LLRs: a candidate (same 3.125 Hz bin, lag and track) tried in an earlier pass is skipped
      when no decode subtracted since then lies within `reuse_df` = 62.5 Hz of it (its baseband window −1.5…8.5
      tones + fine-sync range + the subtracted signal's width); it would get nearly the same LLRs and fail again.
      Python `decode_slot(reuse_df=62.5)`, bench `--reuse-df` (0 = off), C `REUSE_DF` with a per-slot tried table.
      8 busy run-2 slots: candidates processed 19,411 → 12,852 (pass 1 −7%, pass 2 −45%, pass 3 −90%: pass 0's
      ~30 decodes touch nearly the whole band), same 330 decodes; 30 Hz lost 2 of 330.
      **`nn_v2_rs` vs `nn_v2_cy`:** run 2 27,930 → 27,929 (lost `LU3JP KR4HBQ -12`, osd_bp at −22.8 dB; the same
      message decodes in the next two slots), slot 20,505 → 20,504, unconf 1 → 1; run 1 31,957 → 31,952 (5 real
      messages lost), slot 24,449 → 24,444, unconf 3 → 3 (same 3); training recordings 17,586 identical (jt9-only 309);
      AWGN 50% −22.52 / 90% −21.28 unchanged; noise 0 false. Golden C vs Python: 756/756, 600/600, run 2 733/733,
      AWGN 430/430. Python bench time: run 2 54 → 36 min, run 1 54 → 39 min.
      **C timing (2026-11-07, same slots as 7.3, no sleep events):**

      | set | 1 thread mean / max (> 15 s) | 2 threads mean / max |
      |---|---|---|
      | validation run 1 01_40m, first 40 slots | 10.91 / 12.46 (0 of 40), was 15.76 / 17.08 | 7.92 / 9.03, was 11.38 / 12.12 |
      | training 00_40m, first 40 slots | 8.12 / 9.62 (0), was 12.26 / 15.58 | – |
      | training, first 20 slots of each of 10 stations | 4.25 / 11.82 (0 of 200), was 6.00 / 16.98 | – |

      −31% on the busiest receiver: one core now keeps up on every measured slot. Peak RSS 320–530 MB.
      Timing scripts: `data/timing/` (gitignored).
   3c. **Portable build + official ONNX Runtime — DONE 2026-11-07.** Found by the architecture study
      (`docs/arch-study.md`): Homebrew's onnxruntime 1.31.1 runs our graph 2.3–3.7x slower than the
      official release of the same version (libft8nn NN stage 2.18 → 0.94 ms per hypothesis, M4, 1 thread;
      decodes byte-identical). This also explains plan 2's old "ORT 2.4 ms vs torch 0.82 ms" gap.
      `tools/get_onnxruntime.sh` downloads the official C release for the host (macOS arm64/x86_64, Linux
      x64/aarch64) into `third_party/onnxruntime` (osx-arm64 1.31.1 tgz sha256 2e1344a1…896d6f); `c/Makefile` uses it
      by default (fallback Homebrew, then /usr/local; `ORT_PREFIX=` overrides), builds `.so` on Linux and `.dylib`
      on macOS, finds headers in `include/` (official) or `include/onnxruntime/` (Homebrew), and makes
      `-march=native` opt-in (`NATIVE=1`). Code: no variable-length arrays, no `__int128` (`unpack.c` free text by
      bit-serial long division, hex from 4-bit groups: identical to the old code on 2M random payloads, all i3/n3,
      with and without hash tables), `pthread_once`/`clock_gettime`/`timegm` behind small `_WIN32` shims, wide model
      path for ORT on Windows. Clean with `-std=c11 -pedantic -Wvla`. Linux and Windows were built later in CI (below). Golden C vs Python with the official build: 756/756, 600/600, run 2 733/733, AWGN 430/430.
      Paired timing under load (fork's benchmarks running), 6 busy 01_40m slots, 1 thread: Homebrew 11.47 / 11.47 s,
      official 9.14 / 7.61 s per slot, same 280 decodes.
      **Clean timing (2026-11-07 22:31, idle, no power events), official ORT + reuse, same slots as 7.3/7.3b:**
      busiest receiver 01_40m 1 thread 6.93 / max 7.95 s (Homebrew 10.91 / 12.46; this morning's `nn_v2_cy` 15.76),
      2 threads 6.21 / 7.05; training 00_40m 5.29 / 6.49; 10-station sample 2.78 / max 7.51 (0 of 200 over 15 s);
      peak RSS 360–570 MB; decodes byte-identical to the Homebrew run.
      **Linux CI (2026-11-08):** `.github/workflows/linux.yml`, Ubuntu 24.04 x64 + arm64: apt WSJT-X (ft8code), uv,
      `tools/get_onnxruntime.sh`, `make -C c`, pytest, `tools/ci_smoke.py` (random-weight model exported to ONNX,
      8 synthetic slots × 8 strong signals, Python `run_real.py` vs C via `golden_c.py --onnx`; the classical fallback
      metrics decode them, so the whole C pipeline is compared field by field). arm64 run locally with `act` +
      Colima: all steps pass, 25 tests + 1 skip (test_onnx, no model), C == Python 64/64. Found on the way: `.gitignore`
      `data/` also hid `ft8nn/data/` (ldpc.npz, messages.json), so a fresh clone couldn't import `ft8nn`; now
      `/data/` and both files tracked. ft8code tests now skip when WSJT-X is missing. gcc: one
      -Wmaybe-uninitialized false positive in fft.c (buffer filled by the loop above).
      **Windows CI (2026-11-11):** `.github/workflows/windows.yml`, `windows-2025` x64, 2 min 52 s. MSYS2 UCRT64
      MinGW-w64 gcc (MSVC can't build libft8nn: C99 `double complex` arithmetic, `__builtin_ctzll`), official ORT
      `onnxruntime-win-x64-1.31.1.zip` via `tools/get_onnxruntime.sh`, `make -C c CC=gcc`, then native Python:
      17 tests pass + 16 skip (ft8code), `ci_smoke.py` with `models/v3` 57 decodes, C == Python 57/57 in every field.
      `ft8nn_cli.exe` imports only KERNEL32, the UCRT `api-ms-win-crt-*` DLLs and `onnxruntime.dll` (checked in CI).
      `c/Makefile` Windows branch: `build/ft8nn.dll` + import lib, `.exe`, `onnxruntime.dll` copied next to the
      programs (no rpath on Windows), `-static-libgcc`, `-D_USE_MATH_DEFINES` (MinGW hides `M_PI` under `-std=c11`).
      Fixes the first Windows build found: `<windows.h>` defines `near`/`far` empty and `decode.c` has `int near`
      (`#undef`); `ft8nn_cli` named slots by the text after the last `/`, so Windows paths (`D:\...\x.wav`) gave the
      full path as slot name - CI matched 0 of 57, and on real `yymmdd_HHMMSS.wav` slots context a-priori would have
      been silently off. Not covered: the WSJT-X sidecar (`fake_wsjtx` uses `fork()` and POSIX pipes; it and
      `ft8nn_sidecar.cpp` also split paths on `/` only, lines 216 and 161/507).
   3d. **Architecture study (2026-11-07, full log `docs/arch-study.md`; models `runs/{tf,conv,gru,tf_l2,tf_l2kd}_v{1,2}`,
      scripts and logs in gitignored `data/tmp/`, `data/logs/`):
      keep the transformer.** Same v1 → v2 recipe on the M4 (a full transformer training takes 74 min here, not 4 h).

      | model | params | AWGN 50% | fading mod / dist | training rec. | run 2 dec / slot / unconf | NN ms/hyp (official ORT) |
      |---|---|---|---|---|---|---|
      | transformer runs/v2 | 843k | −22.52 | −20.17 / −20.17 | 17,586 | 27,930 / 20,505 / 1 | 0.97 |
      | transformer retrained (noise) | 843k | −22.49 | −20.19 / −20.22 | 17,661 | 27,955 / 20,518 / 5 | – |
      | conv-only (dilated residual) | 839k | −22.38 | −20.17 / −20.08 | 17,650 | 27,953 / 20,532 / 2 | 0.66 |
      | BiGRU | 847k | −22.37 | −20.04 / −20.04 | 17,593 | 27,898 / 20,475 / 4 | 0.56 |
      | transformer 2 layers | 512k | −22.36 | −20.22 / −20.14 | 17,611 | 27,899 / 20,486 / 6 | 0.60 |
      | same, distilled from runs/v2 | 512k | −22.41 | −20.25 / −20.09 | 17,577 | 27,849 / 20,437 / 3 | 0.60 |

      Noise 0/998 for all. Training noise: thresholds ±0.03–0.05 dB, real decodes ±0.3%, but run-2 unconf 1 vs 5 for
      the same recipe (the a-priori gates were tuned on runs/v2; any new network needs them re-checked). Every
      alternative loses 0.08–0.16 dB on AWGN and a lot on synthetic close overlaps (−16 dB: 0.62–0.75 vs 0.89), and is
      level on real data. None meets "within 0.1 dB and ≥ 1.5× faster"; distillation gave nothing over training the
      same size from labels; int8 dynamic quantization is slower than float on the official ORT (0.97–1.14 vs 0.85 ms).
      With the official ORT the NN is about half of a busy slot, so a smaller network would save only ~19%.
   4. **Message plausibility rules — DONE as `nn_v2_pl`.** Planned as "make the false-decode
      gates robust to retraining", but the evidence said otherwise: 19 run-2 false decodes of the six study models,
      re-decoded with their internal evidence (scratch `data/tmp/fa_info.py`), look exactly like real weak decodes
      inside (OSD-family confirmed: hard errors p50 27, expected errors p50 33; false: 23–36 and 13–44), so no LLR
      scaling or gate can separate them. What they say can: `message.plausible` (C `plausible77`) rejects a
      standard message that a station can't send: (1) a CQ with the R flag (`CQ K1ABC R FN42`; 0 confirmed in
      ~197k decodes, 9 of 30 false), (2) a locator past RR99 or a report code above 135 (`+112`), and, for
      OSD-family decodes only (`deep`), (3) a malformed full callsign or one whose first one/two characters are no
      amateur call block in use (`ft8nn/data/call_blocks.txt` + `c/src/call_blocks.h`, 9 + 697 blocks, from
      `tools/gen_call_blocks.py` over WSJT-X's cty.dat; only the coarse blocks are stored). A rejected result lets the
      next decoder stage try. Lesson on the way: some programs pack negative reports as codes 86..135 (T77RN on
      training 08_80m: `R3GO T77RN R-10` = 126), not WSJT-X's 5..34; a first version that allowed only 5..105 lost
      5 jt9-confirmed decodes there; fixed. Rule (3) was found on run-2 false decodes, so run 1 and the training
      recordings are the independent check. Synthetic sets: 4% of the benchmark pool's random calls have unallocated
      blocks, so deep decodes of those are lost there (AWGN 90% −21.28 → −21.24, 50% unchanged).
      **`nn_v2_pl` vs `nn_v2_rs`:** run 2 27,929 → 27,928, slot 20,504 → 20,504, unconf 1 → 0 (`CQ 0V1YXG GG88`
      gone); run 1 31,952 → 31,951, unconf 3 → 2 (`CQ KC9QFS/R R DA52` gone); training recordings 17,586 → 17,583,
      jt9-corroborated 15,420 → 15,420 (removed: `CQ 0T6RPV R GR19`, `CQ HZ9YRN R QR35`, `CQ 196KYK MK66`, jt9 had
      none); noise 0/998; AWGN 50% −22.52. Offline on the study models' run-2 decodes the rules remove 14 of 21
      unconfirmed and 4 "active" decodes that are mis-decodes with a real sender (`VP4TOV WA2BCK +112`,
      `1F8PNC K2AKA DB13` from context AP, `J11WYG/R OA4ENG -22` ×2): per model 1→0, 5→4 (tf retrain), 2→1, 4→1,
      6→2, 3→0. C == Python: 301k random payloads, golden 756/756, 599/599 (and 120-slot 08_80m), run 2 733/733,
      AWGN 429/429.
      **Extended 2026-11-12 to the other message types (with `nn_v3_cc`).** `message.plausible` checked only
      standard messages; the trigger was `FN3EPRKOCCN <...> 73`, an `i3=4` (non-standard call) `osd_bp_cc`
      decode on run 2. New, for OSD-family results (deep): the 11-character call of `i3=4` messages must be
      well-formed (`_c58_ok`: < 38^11, no space inside, at most two `/` with no empty part, the longest part has
      a letter and a digit and starts with a call block in use), and the call fields of DXpedition (`i3=0
      n3=1`) and RTTY Roundup (`i3=3`) messages get the standard messages' test (`_call_ok`); for every stage, an
      EU VHF (`i3=5`) 6-character locator past RR99XX is rejected. Free text and telemetry carry nothing to check.
      **Checked on every saved payload of every tag (runs 1-4 and the training recordings, 160,295 unique),
      also with every payload treated as if OSD had produced it:** the only one removed is an `i3=3` OSD decode
      (`TJ5DBX 5P0B M`, run 4, older tags only, unscorable); no real decode is lost, jt9-corroborated ones
      included; 54% of random `i3=4` payloads fail. Nothing in `nn_v3_cc` changes, so its runs 2-4 numbers stand
      without a re-run. **It does not remove `FN3EPRKOCCN`:** that call is well-formed, and real special-event
      calls look the same (`YO1BRANCUSI`: 2 letters, digit, 8 letters, 38 decodes, 105 jt9/JTDX mentions).
      Corroboration would catch it but loses real decodes: the call in the context (30/60 s earlier) removes 122
      real deep `i3=4` decodes, the call decoded earlier in the session 29 (first decodes of `PC40EUDXF`,
      `YO1BRANCUSI`, `SX200H`, ...) and would make decoding depend on the hash table. The two other `i3=3` OSD
      decodes (`A91TDA 2W2ZUJ`, `F73CMI IL4YAN`, no RTTY Roundup on those dates) also pass; rejecting `i3=3`
      from OSD outright would remove them at no measured cost, but would cost weak contest decodes on that
      weekend (user's call). `tools/ci_smoke.py` now decodes 51, not 57: it draws fully random payloads, and 6
      of them are `i3=5` with an impossible locator. C `plausible77` mirrors it; `tests/test_plausible.py` +3 tests.
   5. **Real noise + synthetic signals — DONE, shipped as `models/v3` (tag `nn_v3`, = `runs/rn_real_seed1`).** `tools/make_noise_bank.py`
      subtracts every `nn_v2_pl` decode from each training-recording slot (never run 1 or 2) and cuts 24 segments at
      random 200..2900 Hz with the decoder's own `Baseband.downsample`: 28,728 × 3,200 complex samples
      (`data/noise/train_bank.npy`, 701 MB). Real receiver noise, AGC, carriers, interference and undecoded weak
      signals; vs the Gaussian noise it replaces: segment power p10–p99 0.37–6.99 (Gaussian 0.83–0.95), 1-s power
      fluctuation 0.35 (0.12). `synth_bb.ChannelCfg.real_noise_p` = share of training rows whose Gaussian noise is
      replaced by a bank segment (added after the band mask); `train.py --noise-bank B --real-noise-p 0.5`.
      `train.py --seed` (new): without it the worker seeds are fixed by the validation sets built just before, so two
      runs of a recipe are bit-identical. Fine-tunes from `models/v2`, lr 2e-4, 4000 steps (21 min each, M4 MPS):

      | model (run 2) | decodes | slot-confirmed | unconf | noise false | AWGN 50% / 90% |
      |---|---|---|---|---|---|
      | `nn_v2_pl` (shipped) | 27,928 | 20,504 | 0 | 0/998 | −22.52 / −21.24 |
      | control, Gaussian only: default / seed 1 / seed 2 | 27,962 / 27,975 / 27,960 | 20,521 / 20,534 / 20,520 | 0 / 0 / 2 | 0 | −22.55 / −22.53 / −22.53 |
      | real noise p 0.5, all 10 stations: default / seed 1 | 28,178 / 28,198 | 20,681 / 20,701 | 1 / 1 | 0 | −22.50 / −22.49 |
      | real noise, 3 stations (8,616 segs) / 5 stations (14,352) | 28,154 / 28,126 | 20,671 / 20,651 | 2 / 2 | 0 | −22.49 / −22.48 |

      Real noise: +146..+176 slot-confirmed over the control mean (20,525; control spread 14), on every bank size;
      AWGN ~0.04 dB worse (90% unchanged). Learning curve flat: 3 receivers already give the whole gain, so more
      recordings for the bank aren't needed. Unconfirmed 1–2 vs control 0–2: within retraining noise; the decodes:
      `HY3TBG 5V5SMW CQ25` (osd0, same frequency as a real decode 2.9 s earlier; 3 of 4 real-noise models),
      `CQ CR4UVW PI49`, `CQ UE6AJV MC49`, `CQ R75NIA/R AL38`. Training-recording counts are no longer a clean test for
      these models (their noise is in the bank); runs 1 and 2 are.
      **Full validation of `nn_rn_real_seed1` vs `nn_v2_pl`** (`tools/validate_full.sh`, `ONNX=` = its export, 1 h 28
      min with 10 workers): run 1 31,951 → 32,244 decodes, slot-confirmed 24,444 → 24,660, unconf 2 → 1
      (`CQ KR9ZUC/R AO63`); training recordings 17,583 → 17,706, jt9-only 309 → 305 (biased, see above); AWGN 50%
      −22.52 → −22.49, 90% −21.24 → −21.24; golden C == Python with its ONNX 764/764, 607/607, run 2 733/733, AWGN
      429/429. Fails the "AWGN 50% not worse" rule by 0.03 dB (~6 of ~190 signals at −22 dB), against +0.8–0.9%
      slot-confirmed on runs 1 and 2. Run 3 (12 more unseen Kiwis, another day): `nn_v2_pl` 26,535 / 19,982 / unconf 1
      → candidate 26,688 / 20,105 / 0; runs 2 + 3 pooled unconf 1 → 1. noise10k (10,000 noise-only slots): 0 false
      for both (bound < ~3 per 10,000). Shipped 2026-11-09 (user's call: accept the 0.03 dB AWGN loss for the real-data gain).
   6. **After that: low-latency decoding for operating** (agreed 2026-11-08). Throughput is fine (busiest receiver 6.9 s
      per 15 s slot on one M4 core, 2.8 s average), but replying in the next slot needs decodes ~1.5–2 s after the
      transmission ends (13.1 s into the slot). Busy 01_40m slots, per pass: 2.4 s / 28 of 45 decodes, 2.2 s / 13,
      1.3 s / 3, 0.4 s / 1. Plan: (1) hand out each pass's decodes as soon as it finishes (C API callback), (2) start an
      early pass before the slot ends (WSJT-X decodes at ~11.8 s on partial audio), (3) parallelise the per-hypothesis
      decoding across cores (today only ONNX Runtime uses threads: 2 threads 6.9 → 6.2 s).
      **Step (1), decodes streamed per pass - DONE 2026-11-11.** `ft8nn_decode_stream()` (C API) calls back after
      every subtraction pass with that pass's decodes, then once with `pass = -1` and the context a-priori decodes:
      the only thing that ever removes an earlier pass's decode is the final `drop_ctx_dupes`, and it only drops
      context decodes, so everything else is final when its pass ends (nothing ever has to be retracted - the
      protocol cannot). `ft8nn_decode`/`ft8nn_decode_at` are unchanged; texts are now unpacked per pass (decoding
      never reads the hash table, only `unpack77` does). `ft8nn_sidecar` sends each batch at once, by frequency
      within a batch; **WSJT-X needed no change**: `Ft8Sidecar::handle_line` emits each decode line on arrival into
      `readFromStdout()`, the path `jt9`'s own multi-pass output takes. `fake_wsjtx --times FILE` logs each
      reply's arrival time. Checks: golden C vs Python under MallocScribble 764/764, 607/607, 733/733, AWGN
      429/429 (as `nn_v3_dtc`); old vs new sidecar on 12 busy slots identical as sets (614 lines); all 8
      `test_sidecar.sh` checks. **Measured** (this M1, idle, `fake_wsjtx --times`, run 1 `01_40m` first 40 slots,
      1,944 decodes, identical as sets old vs new): median slot 14.05 s (slowest 15.67 s) both; **median time to
      first decodes 14.05 -> 5.26 s, mean latency per decode 14.01 -> 7.85 s.** Per pass: pass 0 1,102 decodes
      (56.7%) out at median 5.26 s, pass 1 576 (29.6%) at 10.22 s, pass 2 88 (4.5%) at 13.30 s, pass 3 13 (0.7%)
      at 14.14 s, context 165 (8.5%) at the end, 14.05 s. **Side effect, bigger than expected on this M1:** 7 of
      40 busy slots overran WSJT-X's 15 s request timeout, which drops every reply that comes later - the old
      all-at-the-end sidecar lost those slots entirely. Decodes WSJT-X would have shown within 15 s: 1,546 of
      1,944 (79.5%) -> 1,906 (98.0%). **Next:** (a) context decodes are 8.5% here and the most QSO-relevant ones
      (a station answering), yet wait for the slot's end - first measure how often the final check actually
      drops one, then decide whether sending them with their pass is worth that risk; (b) step (3),
      parallelising pass 0, which carries 57% of the decodes; (c) passes 2-3 cost ~4 s for 5.2% of the decodes.
      **Step (3), every pass on all performance cores, decodes streamed within a pass - DONE 2026-11-11.**
      Exact: the decodes are the same in every field for any thread count (checks below). How:
      - `c/src/par.c`: a pool of worker threads per context (pthreads; Windows threads under `_WIN32`), idle on a
        condition variable between decodes; `ft8nn_open(onnx, n_threads)` now means decode threads (0 = one per core,
        on macOS one per performance core: an efficiency core would hold up the last work items), ONNX Runtime runs
        1 intra-op thread per call and our threads call `Run` concurrently on the shared session. `ft8nn_threads()`.
      - Per pass: candidate search (spectrogram frames and Costas lag rows in parallel, the same additions per
        cell), fine sync per candidate in parallel, then chunks of 32 hypotheses (`NN_CHUNK`: NN batch, classical
        metrics and every decoder stage) in parallel. Each hypothesis is decoded *speculatively*, i.e. even if the
        serial loop would have skipped it, and a serial merge replays the old loop's choices in hypothesis order
        (skip a candidate once decoded, skip a hypothesis within 3 Hz / 0.05 s of a decode of this pass, drop known
        payloads). Wasted work: ~1.4% more BP runs. ONNX Runtime's CPU time per hypothesis is the same for batches
        of 16, 32 and 128, and smaller batches keep all threads busy to the end of a pass.
      - Streaming within a pass: the calling thread merges the finished prefix between its own chunks and hands
        the merged decodes to `ft8nn_decode_stream`'s callback at once (several calls per pass now; the strongest
        candidates come first), up to the first `osd_er`/`osd_bp` decode, which the end-of-pass ghost filter may
        still drop - so texts are unpacked, and the hash table learns callsigns, in exactly the old order.
      - A pass's decodes are reported *before* they are subtracted (subtraction only prepares the next pass), and
        nothing is subtracted after the last pass. Subtraction stays serial (each fit sees the previous one's
        residual), but its alignment search runs in parallel and its two 160,000-point FFTs use a parallel FFT
        (`fft_forward_par`, the top recursion levels as independent sub-transforms, then butterflies in chunks:
        bit-identical to `fft_forward` for 2-10 threads on all four sizes we use); 22 -> ~11 ms per decode
        under load. `baseband_init`'s 192,000-point FFT uses it too.
      - `ft8nn_cli --stream` (decode with `ft8nn_decode_stream`, a `batch` line per callback on stderr), and the
        sidecar defaults to `--threads 0`. `tools/golden_c.py --threads N` (default 4) / `--stream`, so CI's smoke
        test now covers the threaded path on Linux and Windows. `wsjtx/test_sidecar.sh` compares sorted lines,
        because the order *within* a slot now depends on which thread finishes first (the set does not).
      **Checks.** C before (HEAD `51b0971`) vs after, every output field, slots in time order (context a-priori,
      hashes): training 00_40m and 08_80m, run-2 02_80m, run-1 01_40m (20 slots each), all 119 slots of the two
      drifting receivers (run 3 `03_20m`, run 4 `08_12m`, so the DT re-centring and shifted windows are covered:
      1,656 decodes at DT < -1.5 s) and 60 AWGN files - 4 threads streamed and 10 threads non-streamed, 0 lines
      differ (764 / 607 / 733 / 942 / 644 / 4,147 / 429 decodes, the first three and the AWGN count equal to the
      golden counts, the drifting two equal to `nn_v3_dtc`). Golden C vs Python run 2 02_80m 733/733 all fields
      under MallocScribble, streamed and with `--threads 0`; `ci_smoke.py` 57/57; `test_sidecar.sh` all 8 checks.
      Not yet run: the Windows build of `par.c` (CI will), `validate_full.sh` (its Python references for
      `nn_v3_dtc` are not on the mini).
      **Measured** (M4 mini, 4 performance cores, while another session's 8 Python workers kept the load average at
      14-18 - so wall times are upper bounds, and CPU time is the fair comparison): `fake_wsjtx --times`, run 1
      `01_40m` first 40 slots, 1,944 decodes, identical as sets; old sidecar (1 thread) vs new (4):
      median time to first decodes **5.20 -> 0.33 s** (p90 6.34 -> 0.40), slot done 13.00 -> 4.61 s (max 16.89 ->
      5.18), mean latency per decode 7.67 -> 1.76 s, decodes within WSJT-X's 15 s 97.1% -> 100%. Work: 6 busy
      slots, instructions retired 623.5 G (old) vs 625.1 G (new, 1 thread) and 625.3 G (4 threads), +0.3%;
      cycles +6% at 4 threads (shared caches and memory bandwidth on a loaded machine), and user CPU 477.7 ->
      537.4 s in the sidecar run, which also catches more efficiency-core time when 4 threads compete with 8
      other jobs. Peak RSS 497 -> 536 MB. Not yet measured on an idle machine or on the M1 Pro (8 performance
      cores): there pass 0 should take well under a second.
      **Next:** (a) context decodes (8.5% of a busy slot) still wait for the slot's end; (b) the early pass (6a) -
      at ~5 s per busy slot an early request no longer blocks the final one, so `--early` is worth re-testing.
      **6a. Early pass: classical vs truncation-trained transformer.** At ~11.8 s the last ~9 of the 79 symbols are
      missing (for DT ≈ 0.5 s: the third Costas sync block, symbols 72–78, plus data symbols 70–71, i.e. ~6 of the 174
      code bits; more for a later DT). Compare (a) the classical nsym 1/2/3 LLRs with the missing bits at LLR 0,
      against (b) a transformer fine-tuned from `models/v3` with random tail truncation (in some training rows the
      end of the signal is zeroed or replaced by noise, so the network learns LLR ≈ 0 for missing symbols), with a
      control fine-tune without truncation as in 7.5. Measure on truncated audio: run-2 decodes at 11.8 s,
      slot-confirmed and unconfirmed, noise-only false decodes, AWGN 50% threshold at 11.8 s. Also check that (b)
      loses nothing on full-length signals (the usual A/B + AWGN); if so, ship one network for both passes.
      **Measured 2026-11-12/13 (Python, Mac mini; committed `b6b3a4d`).** Tools: `bench/run_real.py
      --truncate 141696` (audio cut at WSJT-X's 41st half-symbol, 11.81 s; the `e118_*` runs below zero-padded it
      to 15 s, and since `bc956b9` the decoder gets only the samples that arrived, as the C library does), `--context-from nn_v3_ccrpc` (the
      early pass gets the *final* decodes of 30/60 s earlier as context, as live), `--prior TAG` (the final pass
      subtracts that tag's early decodes first and keeps them: `decoder.decode_slot(prior=)`), `--early-nn median`,
      `--no-ap`; `bench/run_ours.py --truncate/--early-nn`; `tools/early_miss.py` (why each lost decode is lost).
      Logs `data/logs/e118_*`. Tags: `e118_nn` shipped decoder on cut audio, `e118_cl` classical only, `e118_med`
      + median, `e118_cons` + median, no AP / OSD-BP / OSD-ER; `*fin` = that early pass + final pass with prior.
      - **Run 2 at 11.8 s** (dec / slot-conf / unconf; full `nn_v3_ccrpc` 29,691 / 21,820 / 1): `e118_nn` 27,719 /
        20,471 / 2; `e118_cl` (a) 25,851 / 19,062 / **48** (noise set: 6 false of 100 slots); `e118_med` 28,338 /
        20,907 / 3; `e118_cons` 28,075 / 20,692 / 0. The network already outputs LLR ≈ 0 for symbols past the cut
        (attention leaks a little: setting them to exactly 0 rescues only 12 of 665 cut losses).
      - **AWGN 50% threshold** (full -22.54): `e118_nn` -21.65, `e118_cl` -20.63 (classical full -20.97),
        `e118_med` -22.10, `e118_cons` -21.65 (CQ AP off). The shipped net lost 0.89 dB to the cut, the classical
        metric 0.34 - for DT >= 0.65 s 1.52 vs 0.69 dB. Cause: `model.features` normalises by the median bin power
        over all 79 symbols, which the zeroed tail drags down. Taking it over the symbols that have arrived
        (`model.features(n_valid=)`, C `nn_features(nv)`) brings the cut cost to 0.44 dB (late DT 0.78, ~ classical),
        so a truncation fine-tune (b) has ~0.1 dB left to win and would mean re-checking every gate: not done
        (`synth_bb` `trunc_p` / `train.py --trunc-p` are in place if wanted; `data/noise/train_bank.npy` is not on
        the mini, rebuild it from `nn_v3_ccrpc` decodes).
      - **Why decodes are lost** (`early_miss.py`, `e118_nn`, 2,181 payloads): 1,189 needed a full-length-only
        stage (context, repeat, AP), 665 the missing tail (forced at the right place they fail; a few strong ones
        were already marginal through interference bursts), 200 the candidate search (two Costas arrays instead
        of three: a neighbour's lag outscores the true one), 127 later stages. Losses grow with DT (7% at DT
        0-0.5 s, 18% at 1-1.5 s).
      - **Early + final** (`*fin`), runs 2 / 3 / 4: `e118_medfin` 29,989 / 22,026 / 3, 28,608 / 21,537 / 1,
        49,591 / 35,942 / 2; **`e118_consfin` 29,952 / 21,996 / 0, 28,585 / 21,520 / 0, 49,521 / 35,881 / 1**
        (`TNX 73 GL`, also in the full decode); full `nn_v3_ccrpc` 29,691 / 21,820 / 1, 28,418 / 21,421 / 1,
        48,999 / 35,541 / 2. No early decode is ever dropped by the final pass (nothing to retract).
      - **CPU (Python, shared machine, rough):** early pass ≈ a full decode, final with prior ≈ 0.55 of one, so
        ≈ 1.5x today's work per slot. In C (idle M4, 40 busy slots) this four-pass early pass took 2.73 s mean /
        3.25 max after the 11.8 s request, past WSJT-X's final request 2.6 s later, so it ended at the end-of-slot
        stages (co-channel, repeat, deferred context decodes) at 2.69 s median.
      - **Shipped (user's choice, 2026-11-13): a fixed two-pass early pass** with no co-channel or repeat stage
        (`EARLY_PASSES`), done 1.53 s after the request; results, timing and checks in Next item 1.
9. **WSJT-X integration (`wsjtx/`) — first version DONE 2026-11-09.** `ft8nn_sidecar` speaks the
   fork's external-FT8-decoder protocol (`WSJTX_FT8_DECODER`, `doc/ft8-sidecar-protocol.md`): JSON lines and the
   period's audio on stdin, JSON decode lines and `done` on stdout, stderr into the WSJT-X log. Decided along the
   way: early passes (`final: false`, about 11.8 s and 13.2 s into the period) answer at once with no decodes,
   because WSJT-X skips a request that arrives while the decoder is busy and a slow early pass would cost the full
   pass (`--early` to decode them) - superseded 2026-11-13: the 11.8 s request now gets a short two-pass early
   pass and the final pass reports only what it adds (Next item 1; `--no-early` restores the empty answer); a re-decode (`samples: 0`) replays the last period's audio; `[nfa, nfb]` is
   honoured and decodes are reported in frequency order (since 2026-11-14 the search itself covers [nfa, nfb], clamped to 100–4910 Hz as jt9 does; before, it stopped at 3100 Hz); our CQ a-priori decodes report `ap: 1` and context ones
   `ap: 2`, which WSJT-X shows as `a1`/`a2`; a missing model exits so WSJT-X falls back to its own `jt9`. Measured
   9-12 s per slot on the plain M1 for the busiest 40 m station (M4 mini: 6.9-8.0 s), against WSJT-X's 15 s
   request timeout - the low-latency work in 7.6 matters for live use, and a pass that overruns is logged.
   Next, if wanted: a side-by-side live run in WSJT-X against `jt9` (not tried yet - no WSJT-X build here), and
   `ft8nn_set_mycall` so WSJT-X's own callsign and AP settings can be used (plan 8).
11. **Comparison against JTDX and FT8TW — DONE 2026-11-10.** Report and reproduce commands:
    `docs/decoder-comparison.md`; numbers in "In flight" above. Three things to know before touching this again:
    - **JTDX's decoder cannot read a WAV file.** JTDX deleted WSJT-X's file-reading branch from `lib/jt9.f90`
      (its header now says "Can run as the back end of JTDX only, with data placed in a shared memory region") and
      dropped the `-8` option. The decoder subroutines are untouched, so `tools/jtdx_ft8_file.f90` re-adds file
      mode: it mirrors `lib/jt9a.f90`'s `ndiskdat` branch and fills `params_block` the way `MainWindow::decode()`
      does, then calls JTDX's own `multimode_decoder`. `tools/jtdx_build.py` clones the SourceForge tree
      (`2a0e2be`, 2022-03-01, the last public commit) into `third_party/jtdx` and builds decoder + driver with no
      Qt, hamlib or libusb; it parses the source lists out of JTDX's own CMakeLists so they track the revision,
      and patches two upstream files that modern toolchains reject (`lib/{char,int}.h` Reed-Solomon prototypes,
      `lib/jplsubs.f`'s own `SPLIT` vs the F2023 intrinsic — neither on the FT8 path). It needs gfortran, cmake,
      pkg-config, FFTW and Boost headers (`brew install gcc cmake pkg-config fftw boost`). `tools/jtdx_run.py` runs
      one process per station with all its slots in chronological order, because JTDX keeps cross-slot state (an
      even/odd message memory and a callsign hash table) and loses decodes without it. It passes absolute WAV paths (the decoder runs in
      `data/jtdx-work`; relative ones failed to open before 2026-11-10).
    - **Keep JTDX's `HideFT8Dupes` on** (its own default). With duplicate suppression off it emits weak spurious
      copies of messages it just decoded at unrelated frequencies (+8% decode lines on a spot check), and
      `verify.py` scores those as slot-confirmed because they name a station that really is there.
    - **FT8TW cannot be run and cannot be measured.** Neither FT8TW nor its upstream FT8CN publishes decoder
      source: FT8TW's tree is Java with every JNI entry point commented out, and FT8CN ships the decoder only as a
      prebuilt Android arm64 `libft8cn.so`. ft8_lib (`kgoba/ft8_lib`, `9fec6ca`, `tools/ft8lib_{build.sh,run.py}`)
      stands in on FT8CN's own README grounds (it credits Karlis Goba and says it uses lightweight rather than
      deep decoding); read that row as a floor for the family, not a measurement of the app.
12. **Full-message a-priori ("repeat") stage — DONE 2026-11-11, shipped as the default (tag `nn_v3_rpf`).**
    - **What it does** (`decoder._repeat_stage`, C `repeat_stage` in `c/src/decode.c`, method `rp` /
      `FT8NN_REPEAT`): after the last pass, on the residual, for each sender of a standard context message (30/60 s
      earlier) with no decode in this slot: fine sync at the earlier decode's (f0, dt), NN LLRs clipped to ±2, and
      ρ = Σ l·s / Σ|l| for each earlier message of that sender and ~130 competitors (same calls × R flag ×
      grid/RRR/RR73/73/reports −30..+30, plus the sender's own CQ with its grid). Accept the best if it is an
      earlier message, ρ ≥ 0.40 and it beats the runner-up of the same hypothesis by 0.15. Accepted decodes join
      the slot's decodes, so they are context for the next slots. `bench/run_real.py --repeat off` disables it.
    - **Thresholds chosen on validation run 1 only** (`tools/rp_eval.py`, which emulates the stage from saved
      decodes in minutes): with every receiver given another band's context (6 offsets, all acceptances false),
      **0 of 223,643** tests pass at (0.40, 0.15); at margin 0.10, 1; at ρ 0.35 / margin 0.15, 1. Clip 2 vs 4: same.
      Clipping is needed: interference on a few symbols gave |l| ≈ 9 on bits 0–14 only (shared by every CQ).
      The CQ competitor was added after a run 3 observation (a structural fix, not a threshold; it removed 1–2
      accepts per run).
    - **Results, full decoder** (decodes / slot-confirmed / unconf, `nn_v3` → `nn_v3_rpf`): run 1 32,244 / 24,660 /
      1 → 34,295 / 26,299 / 1; run 2 28,198 / 20,701 / 1 → **29,435 / 21,646 / 1**; run 3 26,688 / 20,105 / 0 →
      27,711 / 20,883 / 1; run 4 45,744 / 33,070 / 2 → 48,008 / 34,840 / 2; **runs 2–4 pooled 100,630 / 73,876 / 3 →
      105,154 / 77,369 / 4** (+4.5% / +4.7%). The new unconf, run 3 `<...> C29IUP +35` at 161.9 Hz, is an `osd0`
      decode (SNR estimate −55.8, the band-edge normalisation issue of plan 7.1), changed in indirectly through the
      context. 4,193 `rp` decodes on runs 2–4. Training recordings 17,706 → 18,489 (jt9-only 305 → 209). AWGN
      −22.49 (no context: unchanged by construction); noise 0/998. Golden: all four PASS. CPU: run times within
      ±1 min of `nn_v3` (38.9 / 38.7 / 52.9 min, 8 workers on the M4).
    - **Stale check** (`tools/rp_stale.py`, the risk `verify.py` cannot see: a sender who moved on, read as
      repeating): of the `rp` decodes whose sender jt9, JTDX or deep JTDX also decoded in that slot, **2,022 of
      2,025 carry the same message**; the 3 others disagree only with JTDX's own `^` hypothesis stage (jt9 decoded
      none of the three), and on each our ρ favoured our message by ≥ 0.18 on the same audio — undecidable here.
    - vs JTDX (pooled): +12.6% / +11.9% over its defaults, +7.6% / +7.2% over its ceiling; JTDX-only slot-confirmed
      pairs 3,069 → 1,719. Next candidates: the 424 second signals within 10 Hz, and the 115 `verify.py` bracketed-
      call asymmetry (user's call).
    - **Combined with DT re-centring, rebased onto `main`'s threaded decoder (tag `nn_v3_dtcrp`, the shipped
      default)**: run 1 34,295 / 26,299 / 1, run 2 29,435 / 21,646 / 1, training 18,489, AWGN −22.49 — all
      identical to `nn_v3_rpf` (the re-centring gate never arms there); run 3 28,206 / 21,266 / 1, run 4 48,433 /
      35,110 / 2; **runs 2–4 pooled 106,074 / 78,022 / 4**, +5.4% / +5.6% over `nn_v3`. Stale check: 1,936 of
      1,939 checkable `rp` decodes agree (the same 3 `^`-only disputes). On the threaded C, the last pass is now
      subtracted when there is context (`main` had dropped that subtraction; the stage needs the residual), and
      repeat decodes go out in the stream's `pass = -1` callback. Golden (MallocScribble): 00_40m 785/785,
      08_80m 627/627, run 2 02_80m 749/749 at 4 threads streaming and at 1 thread, AWGN 429/429.
    - Reproduce: thresholds `uv run python tools/rp_eval.py $V/recordings --decodes data/val/run1 [--shuffle
      --shuffle-offset N] --dump F` (needs `decodes_nn_v3.txt`); A/B `WORKERS=8 tools/ab_run2.sh nn_v3_rpf`, then
      `tools/validate_full.sh nn_v3_rpf` (the stage is the default now); stale check `python3 tools/rp_stale.py
      --decodes data/val/run2 --tag nn_v3_rpf --ref "$V/run2/recordings/{st}/decodes.txt" --ref
      "data/val/run2/{st}/decodes_jtdx.txt"`.
    - **Only competitors a station could send - DONE 2026-11-12, tag `nn_v3_ccrpc` (on top of `nn_v3_cc`; Python +
      C, golden PASS, `validate_full.sh nn_v3_ccrpc` PASS).** Found by the runs 2-4 miss profile
      (`docs/miss-profile-dtcrp.md`, `tools/miss_profile.py`, `tools/miss_replay.py`): of 614 missed exact repeats,
      320 lost only on the margin with the right message scoring best (median ρ 0.64, margin 0.10), and in 226 of
      those the runner-up was a message no station sends - `_successors` built a CQ's competitors like a QSO
      message's, so `CQ K1ABC R FN42` and `CQ K1ABC RR73/73/-12`, one 15-bit field from the truth.
      Change: `decoder._sendable` (C `sendable`) drops from the competitors what `message.plausible` rejects and a
      CQ carrying RRR/RR73/73/a report; QSO messages keep every competitor, the stale-message successors included.
      A sender whose earlier messages are all CQs is then left with no competitor, and its runner-up is
      `REPEAT_SOLO` = 0.35 (the stage took `order[1]` before; in C the runner-up was -1), i.e. it needs ρ ≥ 0.50.
      `REPEAT` stays (0.40, 0.15, 2.0). `decoder.REPEAT_SENDABLE` / bench `--repeat-competitors shipped|sendable`
      (default `sendable`) keeps the plan-12 set reachable.
      **Null on run 1 only** (`tools/rp_competitors.py --shuffle 0..5`, base `nn_v3`, the same 223,643
      wrong-receiver tests as above, which it reproduces exactly: shipped set 0 / 1 / 1 at 0.40-0.15 / margin 0.10
      / ρ 0.35): sendable set with runner-up 0 - **6** false accepts, all uncontested CQs (43,557 tests, worst wrong
      CQ ρ 0.459); runner-up 0.30 - 1; **0.35 - 0, and 1 at margin 0.10**, the same as the shipped set.
      **Emulated first** (same tool, `--real`, both sets chained from saved decodes; the shipped-set emulation
      reproduces 96% of the shipped `rp` decodes): run 1 +153 / +122 slot-confirmed / unconf 1 -> 1; runs 2-4 on
      `nn_v3_dtcrp` +533 / +437 / 4 -> 4, on `nn_v3_cc` +536 / +438 / 4 -> 4 - the two stages add up.
      **A/B on top of `nn_v3_cc`** (fork 1's stage merged; with `--repeat-competitors shipped` the merged code
      reproduces `decodes_nn_v3_cc.txt` on 2,705 of 2,705 sample lines in every field): run 2 29,588 / 21,751 / 1 ->
      **29,691 / 21,820 / 1**, run 3 28,295 / 21,324 / 1 -> **28,418 / 21,421 / 1**, run 4 48,668 / 35,249 / 2 ->
      **48,999 / 35,541 / 2**; **pooled 106,551 / 78,324 / 4 -> 107,108 / 78,782 / 4 (+557 / +458)**, the same
      four unconfirmed; predicted +536 / +438, and 89-96% of the real new `rp` decodes are ones the emulation named.
      `rp` gained 578 (479 slot / 99 active / 0 unconf), lost 63 (uncontested CQs at ρ 0.40-0.50 the floor now
      refuses). Stale check on the new `rp` decodes: 319 of 319 that jt9 / JTDX / deep JTDX also decoded carry
      the same message. Noise 0 / 998 (no context there, so not a test of this stage).
      `validate_full.sh nn_v3_ccrpc` vs `nn_v3_cc`: run 1 34,585 / 26,505 / 1 -> **34,727 / 26,615 / 1** (+142 /
      +110, the same `CQ KR9ZUC/R AO63`); training recordings 18,563 -> 18,677 (jt9-only 197 -> 198); AWGN 50% -22.49 /
      90% -21.24, identical (no context: unchanged by construction); golden C == Python under MallocScribble
      00_40m 815/815, 08_80m 629/629, run 2 02_80m 754/754 (also at 1 thread and 4 threads streaming, and run 4
      02_15m 885/885, 00_20m 898/898 - 13 gained and 6 lost `rp` decodes among them), AWGN 429/429; `ci_smoke.py`
      51/51; `wsjtx/test_sidecar.sh` all checks. 1 h 21 min on the idle M4 with 8 workers, no sleep events.
      **The 12 doubtful `rp` decodes** (an `rp` decode with a reference decoding a different sender within 10 Hz /
      0.4 s and no reference decoding ours; `docs/rp-competitors.md` section 1): none false - 8 real at a different
      spot 4-9 Hz away, 1 a real two-station collision (deep JTDX decodes ours in the same slot), 2 weak `rp`
      chains. No guard: chain decodes (last CRC decode of the sender >= 90 s back) are slot-confirmed as often as
      direct ones on every run, 0 unconfirmed.
      Reproduce: `docs/rp-competitors.md`.

    The investigation that led to it: where JTDX's 3,069 slot-confirmed
    (slot, sender) pairs that `nn_v3` misses come from (runs 2–4 pooled; `tools/diag_ref_only.py --tsv
    data/logs/jtdx_cmp/jtdx_only_slot.tsv`): 75% are below −15 dB (JTDX's SNR); 62.5% come from JTDX's `^`
    tone-matching stage, 12.0% from AP (`*`), 25.5% from plain BP/OSD; 70% are not decoded by jt9 either.
    - **1,675 (55%) are repeats:** the exact text was decoded by `nn_v3` in the same period 30 or 60 s earlier
      within 10 Hz (2,182 earlier at any distance/age). Context AP should catch these and does not.
      `tools/diag_ctx_miss.py` on 300 of them (first gate that loses each): `ctx_gate` (expected bit errors ≥ 48)
      159, no candidate within `CTX_DF`/`CTX_DDT` 68, pinned BP/OSD-2 fails 66, decodes in the residual 5, early-DT 2.
    - **Full-message test** (all 77 bits known, so the whole codeword is; ρ = Σ l·s / Σ|l| between the NN LLRs and
      the hypothesis codeword s = ±1), at the earlier decode's (f0, dt) with no candidate search: right message
      median ρ 0.80, ≥ 0.40 for 90.7%; the right message on 3 receivers on other bands (station absent) max 0.36,
      0 of 899 ≥ 0.40. Projected order of magnitude: +1,500 slot-confirmed on runs 2–4 if it lands near JTDX's rate.
    - **Risk: stale messages.** A payload 1 bit away is still 40–50 codeword bits away, but a perfect signal gives
      such a neighbour ρ up to 0.54 (0.61 at 2–4 bits); wrong messages on the right audio reached 0.70. A fixed
      threshold would emit the previous over after the sender moved on (`-10` → `R-10`), and `verify.py` would
      score it slot-confirmed. The stage must beat the hypothesis's successors (report → R-report → RR73/RRR/73)
      by a margin. False-decode bound: the wrong-receiver test at context-AP scale (211,315) and `noise10k`.
    - **Scorer asymmetry (not fixed, user's call):** 115 of the 3,069 are decoded by us too — we print a resolved
      hashed call as `<SX200H>`, JTDX as `SX200H`, and `verify.py`'s `sender()` treats any `<` as uncheckable.
      Fixing it changes every recorded number slightly in our favour; `verify.py` mirrors the data repo's copy.
    - Also open: 424 (14%) are a second signal within 10 Hz of one we decode (JTDX gets both).
10. Optional later work:
   - More AP types: the a2 MyCall type needs the operator's own callsign, and that is only useful inside an app
     (an `ft8nn_set_mycall` would slot into the same pinned-bit machinery as context AP).
   - Retrain on a bigger model (cheap now: 74 min per transformer training on the M4).
   - Train with an AGC/passband-tilt impairment.
