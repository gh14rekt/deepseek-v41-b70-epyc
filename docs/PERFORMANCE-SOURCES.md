# Where the speed numbers come from

Each row gives a headline speed, the record it was copied from (file and line), and the build and settings it was
measured on. Nothing here is estimated. Where no record exists, the row says **not measured**.

**The shipped configuration** is build tp135 (lab commit `702af143ee`) with the `engine_env` block of the server's
`config.json` and a maximum context of 994,304 tokens. tp135 differs from tp130 only by switches that are off by
default (rux9, idxfilt-3/4, pb-2, obpad-1, klazy-1), diagnostics (ifldiag-1, -1b, -1c) and the server layer
(serve-1, reset-1) (lab commits `688f7bbcb2` to `702af143ee`). So a tp130 run with
the same settings as `config.json` counts as the shipped configuration for the 1M rows.

"Reading" is the prompt (prefill). "Writing" is the answer (decode). "Guessing" is the DSpark draft
(speculative decoding). Its output is the same as without guessing in every record listed here.

Paths:
- `SERVE` = `/home/steve/dsv41-serve/tests` (tests of the shipped server; `out135` is one engine start on 2026-11-17).
- `RUNS` = `/home/steve/dsv41-work/runs` (lab gate summaries).

| What | Value | Source (file:line) | Build and settings |
|---|---|---|---|
| Model load, start to ready | 31.7 s | `SERVE/out135/summary.txt:1` | tp135, shipped config |
| Model load, as the server reports it | `last_load_s` 30.834 | `SERVE/out135/http.txt:1` | tp135, shipped config |
| Weight upload | 183.3 GB in 25.7 s (7.14 GB/s) | `SERVE/out135/engine-reset.log:30` | tp135, shipped config |
| ~3K reading (3,323 tokens) | 5.060 s | `SERVE/out135/summary.txt:7` | tp135, shipped config, after an in-engine reset |
| ~3K reading | 658.2 tok/s (5.15 s) | `RUNS/c130-20261117T0705/summary.txt:146` | tp130, shipped settings at the 1M maximum context (`am1m`) |
| ~3K reading, defaults without kvshard | 685.1 tok/s (4.97 s) | `RUNS/c130-20261117T0705/summary.txt:44` | tp130, no kvshard, no guessing, small maximum context: not the shipped config |
| ~3K writing, with guessing | 153.0 tok/s (256 tokens) | `SERVE/out135/summary.txt:7` | tp135, shipped config |
| ~3K writing, with guessing | 152.20 tok/s | `RUNS/c130-20261117T0705/summary.txt:147` | tp130, shipped settings at the 1M maximum context |
| ~3K writing, without guessing | 99.84 tok/s | `RUNS/c130-20261117T0705/summary.txt:45` | tp130, no kvshard, no guessing: not the shipped config (the server always guesses) |
| Short prompts, writing with guessing | code 146.5, analysis 167.6 tok/s | `SERVE/out135/summary.txt:2`, `:9` | tp135, shipped config |
| Short prompt, writing with guessing, through HTTP | 148.15 tok/s | `SERVE/out135/http.txt:7` | tp135, shipped config |
| Short prompt, writing without guessing | 108.31 tok/s | `RUNS/c130-20261117T0705/summary.txt:68` | tp130 defaults, no guessing |
| ~34K reading + writing with guessing | 33,815 tokens in 51.581 s; writing 133.8 tok/s | `SERVE/out135/summary.txt:11` | tp135, shipped config |
| ~95K reading, without guessing | 668.0 tok/s (95,497 tokens in 142.98 s) | `RUNS/c127-20261117T0230/summary.txt:76` | tp127, no kvshard, no pre-filter: not the shipped config |
| ~95K writing, without guessing | 95.84 tok/s | `RUNS/c127-20261117T0230/summary.txt:77` | same run |
| ~95K reading or writing, shipped config | **not measured** | none | nearest record: 116.97 tok/s with guessing (`RUNS/c128-20261117T0432/summary.txt:151`, tp128), but that run had a check mode on, so it is not a speed record |
| ~194K reading + writing with guessing | 194,000 tokens in 302.320 s; writing 130.3 tok/s | `SERVE/out135/summary.txt:13` | tp135, shipped config |
| ~194K, same test at a 512K maximum context | 302.838 s; writing 130.4 tok/s | `SERVE/out135c/summary.txt:13` | tp135, shipped settings, 512K maximum context |
| ~194K reading, without guessing, with kvshard | 640.5 tok/s (302.90 s) | `RUNS/c127-20261117T0230/summary.txt:137` | tp127, kvshard on, no pre-filter |
| ~194K writing, without guessing, with kvshard | 91.35 tok/s | `RUNS/c127-20261117T0230/summary.txt:138` | same run |
| ~194K reading, without guessing, pre-filter on | 656.3 tok/s (295.61 s) | `RUNS/c131-20261117T0801/summary.txt:566` | tp131, `OWN_IDX_FILT=1`, no kvshard |
| ~194K writing, without guessing, pre-filter on | 93.39 tok/s (64 tokens) | `RUNS/c131-20261117T0801/summary.txt:567` | same run |
| ~700K reading, without guessing | 578.3 tok/s (704,773 tokens in 1218.57 s) | `RUNS/ck1m2-20261116T2344/summary.txt:12` | tp125, kvshard + kvdedup-1 + ropedev-1, no pre-filter |
| ~700K writing, without guessing | 87.55 tok/s | `RUNS/ck1m2-20261116T2344/summary.txt:13` | same run |
| ~700K reading / writing, without kvshard | 591.7 / 89.63 tok/s | `RUNS/c125-20261116T2234/summary.txt:190-191` | tp125, ropedev-1, no kvshard |
| ~700K with guessing | **not measured** | none | |
| ~1M reading, with guessing (993,166 tokens) | 1602.25 s (619.9 tok/s) | `RUNS/c130-20261117T0705/summary.txt:197` | tp130, shipped settings (`s1m_w`) |
| ~1M writing, with guessing | 138.68 tok/s (1,023 tokens) | `RUNS/c130-20261117T0705/summary.txt:198` | same run; draft 1.84 ms + check 21.28 ms per round |
| ~1M reading, without guessing | 618.3 tok/s (1606.23 s) | `RUNS/c131-20261117T0801/summary.txt:696` | tp131, kvshard + pre-filter + `OWN_IDX_FILT_SEL` and `OWN_IDX_FILT_BC` (both opt-in), no `OWN_TP_WEIGHTS` |
| ~1M writing, without guessing | 86.76 tok/s | `RUNS/c131-20261117T0801/summary.txt:697` | same run |
| ~1M recall test (question at the end) | reading 550.5 tok/s (993,210 tokens in 1804.13 s); writing 85.68 tok/s | `RUNS/ck1m2-20261116T2344/summary.txt:49-50` | tp125, kvshard, no pre-filter, no guessing |
| ~1M on tp135 itself | **not measured** | none | no 1M record on tp135 was found; c130 above is the stand-in |

## Notes on the records

- The tp135 server test reports reading as tokens and seconds, not tok/s. The table copies the record as it is.
- In `SERVE/out135/summary.txt:18` the stop-at-end-of-text test prints "DIFFER at None (got 1376, ref 512)", and
  line 20 lists `eos_prefix: False`. The answer ran to 1,376 tokens, and the reference holds only 512. The line names
  no differing token. Every other test in that file, and all 11 HTTP tests (`SERVE/out135/http.txt:2-12`, summary at line 14), passed.
- Rows marked "not the shipped config" are the closest records the lab has. Use them as context, not as the
  shipped speed.
