# Real-data collection (KiwiSDR recordings, jt9 labels, PSK Reporter spots)

All training *signals* are synthetic (`ft8nn/synth_bb.py`, generated on the fly by `train.py`), while since
`models/v3` and `models/v4` half of the training examples mix in real residual receiver noise extracted from the
training recordings (`--real-noise-p 0.5`, `tools/extract_noise.py`). Real off-air recordings are used for three
things (validation recordings are never used for training or threshold tuning):

- **Evaluation:** the training recordings are the in-development "real" benchmark, decoded by `bench/run_real.py`
  and compared with jt9's labels. The unseen validation set (`datasets/ft8-validation-set/runs/r02`, `r05`–`r14`,
  block lists `sets/{small,third,full}.txt`) adds PSK Reporter spots, cross-receiver KiwiSDR confirmations
  (`xconf`), and live OpenWebRX decode streams as ground truth (including `xconf-strict` for exclusive decodes).
- **Residual noise bank (`models/v3`, `models/v4`, `screener.onnx`):** subtracting decoded signals from the 10
  training-recording stations yields real off-air noise windows (`data/noise/train_bank_v4.npy`) mixed into
  synthetic training slots (`real_noise_p=0.5`), and training-recording hypotheses also train `models/v4/screener.onnx`.
- **Design:** the v2–v4 training distributions (`synth_bb.py`, "built from real-recording failures") and most
  decoder stages came from analysing what failed on the training recordings.

Reproducing the pipeline therefore means: (1) the same recordings, checkable against the manifests in
`collect/runs/`, and (2) the tools that made them, in `collect/`. Live radio can't be recorded twice, so a new
collection run gives a *new* data set made the same way, not the same files.

## Tools (`collect/`, Python 3 stdlib only)

| file | what |
|---|---|
| `kiwi.py` | minimal KiwiSDR WebSocket client: USB mode (passband `lo`–`hi`, default 200–3000 Hz; `val.py` asks for 200–5400 Hz since 2026-11-14), AGC on, uncompressed 16-bit PCM at 12 kHz, written as 15 s WAVs aligned to UTC :00/:15/:30/:45 and named `YYMMDD_HHMMSS.wav` (a slot is kept only if recording started within 0.2 s of its boundary) |
| `pskr.py` | minimal MQTT 3.1.1 subscriber for `mqtt.pskreporter.info:1883`, topics `pskr/filter/v2/<band>/FT8/#`; one JSON line per spot plus our arrival time `rx_t` |
| `val.py` | the run driver for the validation runs: `probe`, `probe-fresh`, `record`, `decode` (below) |
| `ft8rec.py` | the run driver of the training recordings (`probe`, `record`, `decode`); `val.py` is its successor |
| `fill.py` | second probe pass of the training run: fills bands `ft8rec.py probe` left empty |
| `verify.py` | scores a decoder's output against PSK Reporter spots and cross-receiver/OpenWebRX confirmers (tiers `slot` > `xconf` > `active` > `repeat` > `unconf`, plus `xconf-strict` / `unconfirmable` with `--others` and block-list scoring with `--set`) |
| `manifest.py` | SHA-256 manifest of a run (`make`, `check`) |
| `datarepo.py` | packs a run folder for its Git LFS data repo (FLAC + xz) and unpacks it byte for byte |

These started as copies of the data repos' `tools/*.py` (`datasets/ft8-training-data` `ft8rec.py`, `fill.py`,
2026-11-03; `datasets/ft8-validation-set` `verify.py`, re-synced 2026-11-28, plus `manifest.py` and `datarepo.py`).
Since 2026-11-14 `collect/{kiwi,val}.py` diverged from the data repos' copies: `collect/kiwi.py` added `lo, hi`
passband parameters, while `datasets/ft8-validation-set/tools/` later evolved independently for the v2 runs
(`r02`, `r05`–`r14`), timing slot boundaries from the Kiwi's reported `sample_rate`, zero-filling SND packet gaps
into `kiwi_info.json`, adding adaptive feed-delay windows in `pskr.py`, and adding `openwebrx.py`,
`receiverbook.py`, `excluded_sites.py`, `blocks.py`, and `sets.py`. Locally, `val.py` and `ft8rec.py` write to
`$OUTDIR` (default `.`) and read the training receiver list from `$TRAIN_SELECTION` (default
`collect/runs/train/selection.json`); `verify.py` reads the validation set from `$V` (default
`datasets/ft8-validation-set`). `tools/run_set.py`, `tools/ab_run2.sh` and `tools/validate_full.sh` call `collect/verify.py`.

Requirements: network access to the Kiwis (HTTP/WebSocket, usually port 8073) and to PSK Reporter MQTT;
`jt9` from WSJT-X on `PATH` for `decode` and the probes (M4 mini: `/usr/local/bin/jt9`, M1:
`$HOME/wsjtx-prefix/build/jt9`, WSJT-X 3.0.2 Improved; it also ships inside `wsjtx.app/Contents/MacOS/`).

## One collection run

```sh
export OUTDIR=data/collect/2026-11-xx        # new run folder (gitignored data/)
python3 collect/val.py probe                  # re-probe the training receivers, choose a band each
# or: random receiverbook Kiwis, excluding every training site
RECEIVERS_JSON=collect/runs/val2/receivers.json python3 collect/val.py probe-fresh
python3 collect/val.py record                 # MINUTES=30 of audio from every receiver + spots (+12 min tail)
python3 collect/val.py decode                 # jt9 -8 -d 3 labels -> decodes.txt, plus a 30-min WAV
python3 collect/manifest.py make $OUTDIR pskr_spots.jsonl selection.json session.json > MANIFEST.sha256
```

- **Passband (since 2026-11-14):** `PASSBAND=200,5400` (default) is the Kiwi USB low/high cut for the probes and the
  recording, saved in `session.json` and each receiver's `meta.json`. Runs 1–4 and the training recordings used
  200–3000 Hz, so they hold nothing above 3 kHz; the decoder now searches to 4000 Hz by default and to WSJT-X's nfb
  (jt9 caps it at 4910 Hz) in WSJT-X. A Kiwi at 12 kHz audio gives a flat response to ~5 kHz at `hi=5400`, −4 dB at
  5.0–5.25 kHz, nothing above 5.5 kHz. jt9 labels use `JT9_RANGE=200,4910` (default; `jt9 -L -H`, jt9's own
  ceiling, written to `jt9_labels.json`; runs 1–4: jt9's default 200–4000) and the binary `JT9` (default `jt9`).
- **probe:** records one slot on each band that suits the receiver's local time (day: 20/17/15/10 m; dusk and
  dawn: 20/30/40/17 m; night: 40/80/30/20 m), decodes it with jt9, then picks greedily: busiest
  (receiver, band) pairs first, one band per receiver, at most 2 receivers per band, at least 3 decodes.
- **probe-fresh:** shuffles the receiverbook list (`RECEIVERS_JSON`, a flattened receiverbook.de/map snapshot),
  keeps one Kiwi per site, drops training sites and the sites of every run in `collect/runs/` (by URL and by lat/lon rounded to 0.1°), keeps only Kiwis whose
  `/status` shows them online with at least 2 free channels and 0–30 MHz coverage, skips any with an inactivity
  or IP time limit shorter than the run, probes up to `PER_BAND` (4) per band in parallel and takes up to `N_RX` (10) with
  ≥ 5 decodes (first 1 per band, then a second and a third where it pays). The shuffle is unseeded.
- **record:** all receivers in parallel from the next slot boundary, reconnecting on errors (up to 5 attempts
  per receiver), while `pskr.py` captures spots for the same bands until 12 min after the last slot: reporters
  upload in batches.
- **decode:** jt9 labels, with jt9's invented `K1ABC …` decodes dropped. Without a MyCall jt9 uses the
  placeholder K1ABC, and its MyCall a-priori pass then "decodes" messages to it.

The training recordings were made with the older driver:

```sh
export OUTDIR=data/collect/train-2026-xx RECEIVERS_JSON=<receiverbook snapshot>
python3 collect/ft8rec.py probe                # random receiverbook Kiwis; seed printed and saved in selection.json
python3 collect/fill.py 8                     # bands still empty: up to 8 more candidates per band
python3 collect/ft8rec.py record
python3 collect/ft8rec.py decode
```

`ft8rec.py probe` shuffles the receiverbook list with a seed (saved in `selection.json`), keeps one Kiwi per
site that passes the same `/status` checks as `probe-fresh`, then probes in up to 8 rounds: each round pairs every
band still unfilled with up to 2 untried receivers whose local time suits it (day 08–17 h: 20/17/15/12/10/30 m,
otherwise 160/80/60/40/30/20 m; any band from round 4) and takes the first with ≥ 3 decodes per band, up to 10.
`fill.py` then probes up to N more site-distinct candidates for each band still missing (day bands 09–16 h local,
night bands 19–05 h). Differences from `val.py`: no PSK Reporter capture, jt9's `K1ABC …` decodes are kept.

Etiquette built in: one audio channel per receiver, at least one channel left free for people, client name
`ft8-recorder`.

## Getting the data on another computer

The recordings are in two public data repos, stored compressed in Git LFS (slot WAVs as FLAC, spots and OpenWebRX
streams as `.xz`, no 30-minute WAVs; ~1.43 GB for `runs/r02, r05–r14` plus ~446 MB archived v1 runs 1–4 in
`ft8-validation-set`, and ~235 MB in `ft8-training-data`). They are git submodules of this repo under `datasets/`, pinned
to the commit the results were made with. Fetch them and unpack in place; unpack restores every file byte for byte
(30-minute WAVs rebuilt from the slots, ignored by the data repos' `.gitignore`, so the submodules stay clean) and
checks the manifests. Needs `git-lfs`, `flac`, `xz`.

```sh
git submodule update --init                      # or clone with --recurse-submodules
(cd datasets/ft8-validation-set && python3 tools/datarepo.py unpack runs \
  --manifest runs/r02/MANIFEST.sha256 --manifest runs/r05/MANIFEST.sha256 --manifest runs/r06/MANIFEST.sha256 \
  --manifest runs/r07/MANIFEST.sha256 --manifest runs/r08/MANIFEST.sha256 --manifest runs/r09/MANIFEST.sha256 \
  --manifest runs/r10/MANIFEST.sha256 --manifest runs/r11/MANIFEST.sha256 --manifest runs/r12/MANIFEST.sha256 \
  --manifest runs/r13/MANIFEST.sha256 --manifest runs/r14/MANIFEST.sha256)
(cd datasets/ft8-training-data && python3 tools/datarepo.py unpack . --manifest MANIFEST.sha256)
```

Code that needs no recordings (the C library, the unit tests, CI) works without the submodules; a plain
`git clone` does not fetch them.

`collect/datarepo.py pack SRC DST` made them (`unpack` is the same file). GitHub's free LFS bandwidth is 10 GiB a
month for the account (~4–5 full clones of both submodules at ~2.1 GB total); `GIT_LFS_SKIP_SMUDGE=1 git clone` plus
`git lfs pull --include=...` fetches only what you need (`GIT_LFS_SKIP_SMUDGE=1 git submodule update --init`, then
`git -C datasets/ft8-validation-set lfs pull --include="runs/**"`).

## Runs archived so far

### Current validation set (`datasets/ft8-validation-set/runs/`, block lists `sets/{small,third,full}.txt`)

All 60 KiwiSDR sites below are disjoint from the training recordings, archived v1 runs 1–4, and `val5`
(`excluded_sites.json`), grouped 3–4 receivers per band (50–1,500 km apart) plus live OpenWebRX real-time FT8 decode
confirmers (`confirmers/`). Block sets (`sets/small.txt`: 16 blocks / 128 scored slots; `sets/third.txt`: 265 blocks /
2,120 scored slots; `sets/full.txt`: 807 blocks / 6,456 scored slots, each block preceded by 2 decoded lead-in slots)
are drawn from these runs (`r05` up to `261117_162815` UTC):

| run | `collect/runs/` | data folder | when (UTC) | bands & regions | receivers (+ OpenWebRX) | slots |
|---|---|---|---|---|---|---|
| r02 | `r02/` | `datasets/ft8-validation-set/runs/r02` | 2026-11-15 ~11:52–12:22 | 15 m, 17 m (EU, Kiwi-only) | 3 + 3 Kiwis | 719 |
| r05 | `r05/` | `datasets/ft8-validation-set/runs/r05` | 2026-11-17 16:08–16:38 | 40 m, 20 m (EU; scored to 16:28) | 3 + 3 Kiwis (+ 33 OWRX) | 720 |
| r06 | `r06/` | `datasets/ft8-validation-set/runs/r06` | 2026-11-17 17:04–17:34 | 10 m (NA) | 3 Kiwis (+ 1 OWRX) | 360 |
| r07 | `r07/` | `datasets/ft8-validation-set/runs/r07` | 2026-11-17 18:06–18:36 | 40 m, 80 m (EU) | 3 + 3 Kiwis (+ 24 OWRX) | 702 |
| r08 | `r08/` | `datasets/ft8-validation-set/runs/r08` | 2026-11-18 00:04–00:34 | 20 m, 30 m (NA + SA Brazil) | 3 + 4 + 1 Kiwis (+ 8 OWRX) | 960 |
| r09 | `r09/` | `datasets/ft8-validation-set/runs/r09` | 2026-11-18 06:03–06:33 | 20 m, 30 m (EU + OC NZ) | 3 + 1 Kiwis (+ 15 OWRX) | 477 |
| r10 | `r10/` | `datasets/ft8-validation-set/runs/r10` | 2026-11-18 12:04–12:34 | 20 m, 17 m (EU + AS Thailand) | 4 + 4 + 1 Kiwis (+ 13 OWRX) | 1,080 |
| r11 | `r11/` | `datasets/ft8-validation-set/runs/r11` | 2026-11-18 19:01–19:31 | 160 m, 80 m (EU) | 3 + 4 Kiwis (+ 11 OWRX) | 840 |
| r12 | `r12/` | `datasets/ft8-validation-set/runs/r12` | 2026-11-18 19:59–20:29 | 30 m, 40 m (EU + AF Canary Is.) | 3 + 1 Kiwis (+ 18 OWRX) | 475 |
| r13 | `r13/` | `datasets/ft8-validation-set/runs/r13` | 2026-11-19 15:32–16:02 | 12 m (NA day) | 3 Kiwis (+ 2 OWRX) | 359 |
| r14 | `r14/` | `datasets/ft8-validation-set/runs/r14` | 2026-11-20 06:20–06:50 | 60 m (EU dawn) | 4 Kiwis (+ 2 OWRX) | 480 |

### Training set and archived v1 validation runs (`val1`–`val5`)

Historical numbers in `STATUS.md` through `9ffe3ce` (`nn_v1`–`nn_v4_scr`) were measured on v1 runs 1–4 below:

| run | `collect/runs/` | data folder | when (UTC) | receivers | slots | spots |
|---|---|---|---|---|---|---|
| training recordings | `train/` | `datasets/ft8-training-data/recordings` | 2026-11-04 03:02–03:33 | 10 (random receiverbook sites) | 1,197 | none captured |
| validation run 1 (v1) | `val1/` | `datasets/ft8-validation-set` | 2026-11-04 22:17:45–22:47:45 | 9 (training receivers, other bands) | 1,077 | 920k |
| validation run 2 (v1) | `val2/` | `datasets/ft8-validation-set/run2` | 2026-11-04 22:28:30–22:58:30 | 9 (fresh sites) | 1,077 | 853k |
| validation run 3 (v1) | `val3/` | `datasets/ft8-validation-set/run3` | 2026-11-09 05:32:00–06:02:00 (Mon) | 12 (fresh sites, none from run 2) | 1,435 | 556k |
| validation run 4 (v1) | `val4/` | `datasets/ft8-validation-set/run4` | 2026-11-09 15:00:00–15:30:00 (Mon) | 15 (fresh sites, none from runs 2–3) | 1,790 | 1,473k |
| validation run 5 (v1) | `val5/` | local only: `data/collect/2026-11-14-run5` | 2026-11-14 17:15:45–17:45:45 (Sat) | 16 (fresh sites, none from runs 1–4; **200–5400 Hz passband**) | 1,909 | 1,196k |

Each `collect/runs/<run>/` holds `selection.json` (receivers, bands, probe results), `session.json` (times,
bands, MQTT topics) and `MANIFEST.sha256`. Run 2 also holds the receiverbook snapshot it was drawn from (runs 3, 4 and 5 reused it, `N_RX=16 PER_BAND=6`: 12, 15 and 16 passed; run 4 via the data repo's `tools/scheduled_run.sh`, which waits for a set UTC time); the
training run holds its `record.log`, and its `selection.json` is the original (probe seed 372751130, plus the
receiver that was replaced).
Check a copy of the data with

```sh
python3 collect/manifest.py check collect/runs/train/MANIFEST.sha256 datasets/ft8-training-data
for r in r02 r05 r06 r07 r08 r09 r10 r11 r12 r13 r14; do
  python3 collect/manifest.py check collect/runs/$r/MANIFEST.sha256 datasets/ft8-validation-set/runs/$r
done
# Archived v1 runs:
python3 collect/manifest.py check collect/runs/val1/MANIFEST.sha256 datasets/ft8-validation-set
python3 collect/manifest.py check collect/runs/val2/MANIFEST.sha256 datasets/ft8-validation-set/run2
```

## Known gaps (training recordings)

- The receiverbook snapshot the training probe used was not saved, so the seed alone can't replay the selection.
  (`collect/runs/val2/receivers.json` is a later snapshot, from 2026-11-04 17:27.)
- The 160 m receiver: the chosen one (EI6IZ, `http://88.81.100.130:8073/`, listed under `replaced` in
  `selection.json`) was too busy for all 5 attempts (`record.log`), and K1RA's 160 m Kiwi was recorded instead from
  03:03:30Z (`[04 160m replacement] done: 120 slots`). That replacement was done outside these scripts.
- Its jt9 labels still contain 5 `K1ABC …` lines: `ft8rec.py` doesn't filter them.
- No PSK Reporter spots: `ft8rec.py` doesn't capture them, so the training recordings have jt9 labels only.
- The jt9 build used for the labels isn't recorded (Python was 3.12.14, from the run's `.tool-versions`). Both
  the M4 mini (`/usr/local/bin/jt9`) and the M1 (`$HOME/wsjtx-prefix/build/jt9`) now have WSJT-X 3.0.2 (Improved).
