# `ft8nn_sidecar` — this decoder inside WSJT-X

`ft8nn_sidecar` makes WSJT-X decode FT8 with this project's decoder (`libft8nn`, `models/v5`)
instead of its own `jt9`. It is WSJT-X's *external FT8 decoder*: a long-running process that WSJT-X
starts at startup and hands each FT8 decode pass to. WSJT-X then turns the answers into `jt9` output
lines and runs them through its usual path, so nothing downstream notices — false-decode filtering,
`ALL.TXT`, the Band Activity and Rx Frequency windows, UDP, PSK Reporter and auto-sequencing all
work as before.

The decoder lives here, in this project; WSJT-X is only told how to start it. It needs the WSJT-X
with the sidecar interface (`WSJTX_FT8_DECODER`, `doc/ft8-sidecar-protocol.md` in that tree).

## The interface

One compact JSON object per line, plus the audio as raw bytes:

| | |
|---|---|
| WSJT-X → us, stdin | `{"type":"hello","v":1,…}` once at startup; `{"type":"decode",…}` per pass, **immediately followed by `samples` × 2 bytes** of mono signed-16-bit little-endian 12 kHz audio (sample 0 = start of the T/R period); `{"type":"quit","v":1}` at shutdown |
| us → WSJT-X, stdout | one `{"seq":N,"snr":…,"dt":…,"freq":…,"msg":"…"}` per decode, sent as soon as the decoder has it (below), then exactly one `{"seq":N,"done":true}`, flushed line by line |
| stderr | free-form text, copied into the WSJT-X log |

A request carries `utc` (`hhmmss`), `pass` (`nzhsym`, how much audio was captured), `final` (the
last pass of this period), `disk`, `period_start`, `dial_freq`, `special_op` and **every** field of
`dec_data.params` under its C name. WSJT-X won't send another request until `done` arrives, and
gives up on one that takes longer than `max(5 s, T/R period)` — 15 s for FT8.

Only FT8 comes here. Every other mode, and Fox and SuperFox FT8, stay with WSJT-X's own `jt9`, and
FT8 goes back to `jt9` if this process exits or crashes — so there is nothing for us to forward and
no other mode to implement. `doc/ft8-sidecar-protocol.md` in the WSJT-X tree is the full spec and
`Decoder/Ft8Sidecar.cpp` its implementation.

The decode lines WSJT-X builds from our replies are `jt9`'s FT8 output lines
(`lib/decoder.f90` format 1001):

```
(i6.6, i4, f5.1, i5, ' ~ ', 1x, a37, 1x, a2)
030200 -12 -0.3  213 ~  M9DNC K4WH EM95                         
     hhmmss  snr   dt  freq         message (37 cols)        a<n>
```

The column positions matter: WSJT-X reads `snr`, `dt` and `freq` back out by column
(`Decoder/decodedtext.{h,cpp}`), so our numbers have to stay inside those field widths, and the
tests check every line against them.

## Building

```bash
tools/get_onnxruntime.sh      # once: the official ONNX Runtime build, into third_party/
make -C c                     # libft8nn
make -C wsjtx                 # build/ft8nn_sidecar and build/fake_wsjtx
```

No other dependencies: the protocol is JSON lines and raw audio on a pipe, so there is no Qt and no
shared memory here (`json.h` is a 200-line reader for the handful of fields we use).

## Using it with WSJT-X

```bash
WSJTX_FT8_DECODER="$HOME/github/ft8-nn/wsjtx/build/ft8nn_sidecar --model $HOME/github/ft8-nn/models/v5/ft8nn.onnx" \
  /Applications/wsjtx.app/Contents/MacOS/wsjtx
```

The command line is split into words with quoting honoured, but no shell runs it: put variables or
pipes in a wrapper script. On macOS, an app started from Finder or the Dock sees no shell
environment, so either start WSJT-X from a terminal as above or

```bash
launchctl setenv WSJTX_FT8_DECODER "$HOME/github/ft8-nn/wsjtx/build/ft8nn_sidecar --model $HOME/github/ft8-nn/models/v5/ft8nn.onnx"
```

and restart the app. Without `--model`, `$FT8NN_MODEL` is used, then `ft8nn.onnx` next to the
binary, in `$WSJTX_DATA_DIR` or `$WSJTX_SHARE_DIR` (WSJT-X exports both), or in `../models/v5` (falling back to `../models/v4` / `../models/v3`) of a
source tree. If no model can be opened the process exits at once: WSJT-X logs that, says so in the
status bar and falls back to its own `jt9`, which is more useful than a session that decodes nothing.

To see what it is doing, watch the WSJT-X log: `[ft8nn] model …/ft8nn.onnx, 8 decode thread(s)` and
`[ft8nn] hello from WSJT-X 3.0.0` appear at startup, and `-v` adds a line per decoder pass and one
per WSJT-X pass (`seq 7:   decoder pass 0: 28 decode(s) sent at 2.41 s` …
`seq 7: utc 123015 pass 50 (172800 samples) -> 37 decode(s) in 2.8 s`).

## What it does and does not do

- **A short early pass, then the final one.** WSJT-X asks for a decode at about 11.8 s and 13.5 s
  into the period as well as at 14.4 s, and skips a request that arrives while we are still busy —
  so an early pass must be done before the final request. The 11.8 s request gets a short early
  pass (`ft8nn_decode_early`: two subtraction passes on the audio so far, unscaled `max_cand = 600`,
  no co-channel, 3×3 refinement, Chase, repeat, or `post_pass` stage, and no CQ a-priori or OSD
  stages that made false decodes on cut signals): on busy 40 m (`~55` decodes/slot, idle **8-core
  Apple M1**'s 4 performance cores, `models/v5`) it takes **1.86 s** (`1.89 s` max; **1.12 s** with
  the ORT pre-screener on Linux/Windows) and reports ~78% of the slot's decodes, its first ones
  ~0.2 s after the request. The 13.5 s request is answered at once with nothing. The final pass
  (`ft8nn_decode_final`) subtracts the early decodes first and reports only what it adds (`3.95 s`
  combined early + final per busy slot on the M1, `3.49 s` under ORT + screener, ~1.8× faster on the M4 mini).
  An early pass that took longer than the 2.6 s until the final request is logged. `--no-early`
  answers early requests with no decodes, as before. A period whose start time is unknown gets no
  early pass (its final pass could not be matched to it).
- **Decode speed matters.** WSJT-X gives up on a request after 15 s for FT8, and the next period's
  request arrives at the same time. A decode uses every performance core: on busy 40 m (`~55`
  decodes per slot, `models/v5` on the idle 8-core Apple M1's 4 performance cores) the first
  decodes reach WSJT-X ~0.2–0.3 s after the request and a full single-shot slot finishes in
  **3.43 s** (`3.58 s` max; `6.67 s` on 1 thread, `3.50 s` 4T under cross-platform ORT + screener;
  ~1.8× faster on the M4 mini; `models/v4` remains available if lower CPU is preferred). Watch the `-v` timings — a pass that
  overran is reported on stderr, and so in the WSJT-X log.
- **Re-decodes are honoured.** When the user clicks Decode, WSJT-X sends `samples: 0`, meaning "the
  audio you were sent last, again"; we keep the last period's samples for that.
- **Decodes stream out as the decoder finds them.** The decoder works in subtraction passes; within
  a pass the strongest candidates are tried first, and decodes are sent in batches while the pass
  is still running and when it ends. WSJT-X shows a decode line (and auto-sequencing acts on it) as
  soon as it arrives, exactly as with `jt9`'s own multi-pass output. Context a-priori decodes
  (`a2`, deferred so a later pass can still decode that station's real message and rule them out)
  and the post-subtraction residual stages — co-channel, 3×3 refinement, cross-slot Chase, repeat
  (`a3`), and targeted `post_pass` — are sent in the final end-of-slot batch. Within each batch the
  order is by frequency.
- **All performance cores by default.** A decode runs on one thread per performance core
  (`--threads N` to change that); the decodes are the same for any number of threads.
- **`[nfa, nfb]` is searched, as `jt9` searches it** — the decoder looks for signals in the frequency
  range of WSJT-X's waterfall settings, clamped as `jt9` clamps it (100..4910 Hz), and drops any decode
  that fine sync moved outside it. `--no-range` ignores the range: the decoder's default 150..4000 Hz,
  everything reported. (Before 2026-11-14 the search stopped at 3100 Hz whatever WSJT-X asked for.)
- **A-priori annotations:** `"ap":1` marks our CQ a-priori decodes, `"ap":2` the context ones
  (pinning the callsign(s) of a message the same station sent **30–180 s** earlier on the same TX
  parity) and `"ap":3` the repeat stage's (that station's earlier message from **30–180 s** back —
  or a clear-winning sendable successor — tested whole against the residual audio without CRC);
  CRC-verified co-channel, refinement, and cross-slot Chase decodes carry `"ap":0`. `jt9` has no
  equivalent of `a2` or `a3`; WSJT-X shows them as `a1`, `a2` and `a3`. We never set `lowconf`.
- **Ignored `params` fields:** `ndepth`, `nfqso`/`ntol`, `lft8apon`/`lapcqonly`/`napwid`,
  `nQSOProgress`, `mycall`/`hiscall`/`hisgrid`, the `ft8md` options — this decoder has its own
  settings and its own a-priori decoding, and does not take WSJT-X's.

## Other ways to run it

```bash
wsjtx/build/ft8nn_sidecar --model models/v5/ft8nn.onnx slot1.wav slot2.wav   # like 'jt9 -8 file.wav'
```

With `.wav` files on the command line it decodes those instead of talking to WSJT-X, printing the
same `jt9` lines WSJT-X would build (`--sequence`: an early pass on the first 11.8 s, then the final
pass on 14.4 s, as the sidecar does live). Slots named `yymmdd_HHMMSS.wav` also get context a-priori
decoding, as in `c/tools/ft8nn_cli`. That is how the tests compare the protocol path against a plain
decode of the same audio.

## Tests

```bash
make -C wsjtx test                       # needs datasets/ (docs/data-collection.md)
```

`fake_wsjtx` is WSJT-X's half of the protocol: it starts the decoder, sends `hello`, feeds slots
with their audio, reads the replies, formats each one into the `jt9` line WSJT-X would build from it
(`Ft8Sidecar::format_jt9_line`), and sends `quit`. `test_sidecar.sh` then checks that

1. the protocol path gives exactly the decodes a plain decode of the same audio gives,
2. every line WSJT-X builds from our replies has `jt9`'s FT8 column layout,
3. `[nfa, nfb]` is searched and kept exactly (the same decodes as file mode `--range NFA NFB`, inside
   the range), and a narrower request gets nothing outside it,
4. an early pass (`final: false`) decodes by default, and nothing with `--no-early`; and WSJT-X's
   live sequence of requests (`fake_wsjtx --sequence`: 11.8 s, 13.5 s, 14.4 s) gives exactly what
   file mode `--sequence` prints, nothing at 13.5 s, and no message twice in a slot,
5. a re-decode (`samples: 0`) decodes the same audio again, line for line,
6. a line that is not JSON is logged and skipped instead of breaking the stream,
7. `quit` makes the decoder exit within 1 s (`fake_wsjtx` kills it, and fails, if it does not),
8. a missing model is a clean non-zero exit, so WSJT-X falls back to its own `jt9`.

`fake_wsjtx --times FILE` also writes each reply's arrival time (seconds after the request and its
audio were written), which is how the streaming latency is measured.

Every run also checks that each reply echoes its request's `seq`: `fake_wsjtx` fails on a reply
whose `seq` is missing or belongs to another request, which is what WSJT-X would drop.
