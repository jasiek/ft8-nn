# Running experiments on the Mac mini

The decoder benchmarks are CPU-bound across multi-process slot workers (after candidate reuse, `BP_STOP`, and Tier-2
gating, `SoftDemod` neural inference is the largest single share of slot CPU — accelerated on macOS via Apple
`Accelerate` AMX in `c/src/nn_accel.c` and via ONNX Runtime + `screener.onnx` elsewhere), so a second idle Mac
roughly doubles experiment throughput. Day-to-day runs use two Mac minis: an **8-core Apple M1 (4P+4E)** and a **Mac
mini M4 (4P+6E)** (`ssh mini`, ~1.8× faster; an M1 Pro 8P+2E was also used in earlier runs). Folder layout:

```
~/tmp/ft8-nn                              this repo
~/tmp/ft8-nn/datasets/ft8-validation-set  submodule: KiwiSDR recordings + PSK Reporter spots (read-only)
~/tmp/ft8-nn/datasets/ft8-training-data   submodule: training recordings (read-only)
```

## One-time setup

### On the mini (at its keyboard)

1. System Settings → General → Sharing → **Remote Login** on.
2. `scutil --get LocalHostName; whoami; sysctl -n machdep.cpu.brand_string` (note the host name and user).
3. Homebrew (also installs the compiler, git, make), then uv. ONNX Runtime comes later: Microsoft's official build,
   fetched by `tools/get_onnxruntime.sh` in the repo once it is on the mini (Homebrew's build runs the model 2.3x slower).
   ```sh
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
   eval "$(/opt/homebrew/bin/brew shellenv)"
   brew install uv
   ```

### On the main machine

4. A plain SSH key for the mini (the default key is a hardware security key that needs a touch per connection,
   which blocks unattended runs). Replace HOST and USER:
   ```sh
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_mini -N "" -C "ft8nn mini"
   cat >> ~/.ssh/config <<'EOF'

   Host mini
     HostName HOST.local
     User USER
     IdentityFile ~/.ssh/id_ed25519_mini
     IdentitiesOnly yes
   EOF
   ssh-copy-id -i ~/.ssh/id_ed25519_mini.pub mini
   ssh mini 'uname -m; sysctl -n machdep.cpu.brand_string hw.ncpu; /opt/homebrew/bin/uv --version'
   ```
5. Copy everything and build (about 3 GB the first time; later pushes only send changes):
   ```sh
   tools/mini.sh push
   ```
   This copies the working tree **including uncommitted changes** (no git push needed), the model in `runs/`,
   `data/`, the unpacked data submodules in `datasets/`, and the Claude Code memory for this project
   (`~/.claude/projects/<path>/memory/`). Then it runs `uv sync`, `tools/get_onnxruntime.sh`, and `make -C c` on the mini.
6. Smoke test (C library + ONNX model):
   ```sh
   tools/mini.sh run './c/build/ft8nn_cli models/v4/ft8nn.onnx $(ls datasets/ft8-validation-set/runs/r07/00_40m_*/slots/*.wav | sed -n 6p) | head -5'
   ```
7. Check that both machines decode identically before trusting any A/B from the mini: run `sets/small.txt` (or one
   station) there with `models/v4` and diff against this machine's output:
   ```sh
   tools/mini.sh run 'python3 tools/run_set.py --set small --decoder ft8nn --tag mini_check --workers 6 --verify'
   tools/mini.sh pull
   diff -r -x 'verified_*.tsv' -x '*.log' -x '*.txt' data/val/small/mini_check data/val/small/nn_v4 && echo IDENTICAL
   ```
   (Or compare against the current baseline tag from `STATUS.md`.)

## Working on the mini directly

Everything also runs in the mini's own checkout (no SSH layer). Two extra setup steps when setting up without
`tools/mini.sh push`: `.python-version` pins Python 3.12 (uv otherwise picks a newer Python without an onnxruntime
wheel), and `tools/get_onnxruntime.sh` fetches ONNX Runtime for `make -C c`. WSJT-X (Improved fork 3.0.2,
`/usr/local/bin/jt9`, `/Applications/wsjtx.app/Contents/MacOS/ft8code`) is installed since 2026-11-05, so all 119
`pytest` tests pass (`103 passed, 16 skipped` on machines without `ft8code`). Speed with `c/build/ft8nn_cli`
(`models/v4`): ~4 s/slot/core on the 8-core M1 and ~2.2 s/slot/core on the M4 mini (`small.txt` takes ~2 min in C,
`third.txt` ~30 min in C on 6 M1 workers). Decodes were verified identical across machines. macOS background work
(Siri, Spotlight indexing after a big copy) can slow a run several-fold: check `uptime` before trusting a timing.

## Day to day

```sh
tools/mini.sh push                                         # after every code change
tools/mini.sh run 'tools/ab_run2.sh nn_v4_xx'              # quick A/B: noise + sets/small.txt (SET=third before commit)
tools/mini.sh run 'tools/validate_full.sh nn_v4_xx'        # full check before a commit (third.txt + train + AWGN + C golden)
tools/mini.sh pull                                         # bring decodes + logs back; score/compare here
```

Long runs: start them under `nohup` and `caffeinate -dims` so sleep or a closed SSH session does not interrupt them, e.g.
`tools/mini.sh run 'nohup caffeinate -dims tools/validate_full.sh nn_v4_xx > data/logs/nn_v4_xx.out 2>&1 &'`.
Set `WORKERS=` for the mini's core count (M4: 8, M4 Pro: 10–12).

Commits are made on the main machine only, so there is a single git history; the mini is a compute box.

## Resuming the Claude Code work on the mini itself

To work there directly rather than drive it from the main machine:

1. Install Claude Code on the mini, `cd ~/tmp/ft8-nn`, run `claude`.
2. Say: "carry on with the plan in STATUS.md". The memory copied by `tools/mini.sh push` holds the working
   preferences (explain in detail, update STATUS after each commit, read-only folders, compare with jt9 by exact text).
3. WSJT-X (`jt9`, `ft8sim`, `ft8code`) is installed on the mini as well (Improved fork 3.0.2), so new synthetic
   benchmark sets and jt9 baselines can be made there too.
