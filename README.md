# DeepSeek V4.1 Flash on six Intel Arc Pro B70 cards

This repo runs DeepSeek V4.1 Flash on six Intel Arc Pro B70 cards, with a context window of up to about 1 million
tokens and an OpenAI-compatible API on your network. It uses our own inference engine, written from scratch in SYCL
for these cards. It is not llama.cpp or vLLM.

Everything needed to set up your own copy is here:
- the engine source,
- the build and install scripts,
- the API server and chat page,
- the host settings that kept the machine stable,
- notes on every speed-up and what each one measured.

The full research history (every build, gate and failed idea) is in the lab repo,
[steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab), under
`experiments/own-xpu-runtime/`.

## What you get

- **The model:** DeepSeek V4.1 Flash, Unsloth's `UD-IQ2_XXS` GGUF (about 300 GB, including the 135 GB engram
  table), on six 32 GB cards.
- **The API:** `/v1/chat/completions`, `/v1/completions` and `/v1/models`, with streaming, tool calls, stop strings
  and thinking on or off. There is also a chat page at `/`.
- **Guessing (speculative decoding)** with the official DSpark draft model. It makes answers faster and never changes
  them. The shipped build's answers were checked token for token against the plain run without guessing.
- **Context up to 994,304 tokens.** A follow-up turn only reads its new words, even deep into a long conversation.
- **Self-recovery after a freeze or reboot.** The server starts at boot, checks the host and loads the model in
  about 31 seconds. With the optional watchdog, a hung host resets itself after 3 minutes.

## Measured speed

All numbers are from the shipped engine settings on the reference host (below). Every answer was compared token for
token with a plain run without guessing, and all were the same.

| Prompt length | Reading the prompt | Writing the answer (guessing on) | Record |
|---|---|---|---|
| 82 tokens (code task) | 0.44 s | 146.5 tok/s | t135 |
| 113 tokens (analysis task) | 0.21 s | 167.6 tok/s | t135 |
| 3,323 tokens | 5.06 s | 153.0 tok/s | t135 |
| 33,815 tokens | 51.6 s | 133.8 tok/s | t135 |
| 194,000 tokens | 302.3 s | 130.3 tok/s | t135 |
| 993,166 tokens (~1M) | 1,602.3 s (619.9 tok/s) | 138.68 tok/s | c130 |

- The model loads in 31 s (the server log at every boot since 2026-11-17).
- t135 is the shipped tp135 build with the server's settings, after in-engine conversation resets. It is recorded
  in [server/tests/t135-summary.txt](server/tests/t135-summary.txt).
- c130 is the 1M gate on build tp130. It has the same defaults and the same served settings; tp135 only added the
  server mode and opt-in switches. See [docs/PERFORMANCE-SOURCES.md](docs/PERFORMANCE-SOURCES.md) for every source
  line.

## Hardware and software it was built on

| Part | Reference host |
|---|---|
| Cards | 6 x Intel Arc Pro B70, 32 GB each, each in its own x16 slot on a CPU root port |
| Board / BIOS | ASRock Rack TURIND8-2L2T, BIOS 11.02, SMT (hyper-threading) **off** |
| CPU | AMD EPYC 9015, 8 cores |
| Host memory | 15 GiB, plus 36 GB of swap. Memory is the tightest limit at 1M context; more is better. |
| Model drive | Samsung 9100 PRO NVMe. The engine reads the engram table from disk while it answers. |
| OS / kernel | Ubuntu 24.04.4, kernel 7.0.0-38-generic, `xe` driver, kernel option `iommu=pt` |
| Card firmware | GuC 70.83.0 (from linux-firmware.git; check with `scripts/check-host.sh`) |
| GPU stack | Intel compute runtime 26.22.38646.7, Level Zero loader 1.28.6 (Intel's Ubuntu PPA packages) |
| Compiler | Intel oneAPI DPC++/C++ 2026.1.1 (`icpx`) |

The engine's weight split, kernel choices and memory plan are made for exactly six of these cards. Other card
counts or models need engine work.

## Set it up

You need about 310 GB on a fast NVMe drive, the oneAPI Base Toolkit 2026.1, the Intel GPU packages above,
`build-essential cmake git python3-venv`, and the `hf` command (`pip install -U huggingface_hub`). Your user must be
in the `render` group (for the cards) and the `adm` group (so the start checks can read the kernel log).

```bash
git clone https://github.com/steveseguin/deepseek-v4.1-flash-b70
cd deepseek-v4.1-flash-b70
cp settings.env.example settings.env      # set MODEL_DIR (where the 310 GB go), the context size, etc.
./scripts/check-host.sh                   # what you have next to what the reference host runs

# 1. Host: in the BIOS turn SMT off. Then install the boot-time stable settings (and, if your board has a BMC,
#    the hardware watchdog), and reboot.
sudo ./host/install-host.sh --watchdog
sudo reboot

# 2. Model, tokenizer, engine
./scripts/download-model.sh               # ~310 GB from Hugging Face (resumable)
./scripts/build-tokenizer.sh              # llama.cpp's tokenizer for the server (CPU only, a few minutes)
./scripts/build-engine.sh                 # the engine, about 25 minutes, needs ~8 GB free host memory

# 3. Server
./scripts/install-server.sh               # venv, config, systemd service, the `dsv41` command
sudo systemctl start dsv41-server
dsv41 status                              # "ready" after about a minute
server/venv/bin/python -I server/tests/t_http.py   # 12 web tests; expect "SUMMARY ALL PASS"
```

What each step does is written at the top of its script.

## Use it

- **API base URL:** `http://<host>:8000/v1`. Any API key works; the server does not check it.
- **Chat page:** `http://<host>:8000/`
- **Models:**
  - `deepseek-v4.1-flash` thinks first.
  - `deepseek-v4.1-flash-chat` answers without thinking.
- **Thinking per request:** `"enable_thinking": false`, or `"reasoning_effort": "low" | "medium" | "high" | "max"`,
  or `"chat_template_kwargs": {"enable_thinking": false}`. The thinking text arrives as `reasoning_content` and the
  answer as `content`.
- **Answers are greedy:** each one is the model's single best text. `temperature`, `top_p` and other sampling
  settings are accepted and ignored.

```bash
curl http://<host>:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-chat",
  "messages": [{"role": "user", "content": "Say hello in five words."}],
  "max_tokens": 40}'
```

### One conversation at a time

The engine keeps the latest conversation on the cards:
- A follow-up turn only reads the new words.
- A different conversation clears the cards in a few milliseconds and is read from the start, at about 600 tokens/s.
- A second client waits until the first answer is done.

### Commands

`dsv41 status | start | stop | restart | logs | test`. The logs are in `server/logs/`.

## Keep it reliable

Read [docs/STABILITY.md](docs/STABILITY.md) before running this for real. The short version:

- **Run the stable mode:** SMT off in the BIOS, card links at PCIe Gen4 instead of Gen5 (set at every boot by
  `b70-stable-boot.service`), and one-at-a-time card-to-card exchanges (the engine's default).
- **Load the model only at boot.** On the reference host, every load at boot passed. Every extra load started while
  the machine was up froze the host (3 of 3). If you need to restart the model, reboot the machine rather than
  running `dsv41 restart`. At 1M context, a reload can also fail on host memory.
- **Turn on the hardware watchdog.** `install-host.sh --watchdog` sets it up so a hung host resets itself after
  3 minutes. The server then comes back by itself, including after the replayed error record that a freeze leaves.
  Some freezes came from the platform, with nothing of ours running.
- **Never** use the switches listed under "Do not use" in [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md).

## What is in this repo

| Path | What it is |
|---|---|
| `engine/` | The engine source, the lab's build tp135 unchanged (see [docs/SOURCE.md](docs/SOURCE.md)). `planning/dsv41-fixtures/own_run_v41.cpp` is the program; the kernels are in `src/stage2/packet3/`; `tools/bench/` and the `test_*.cpp` files are the bit-for-bit kernel checks; `profiles/` holds the weight placement. |
| `data/` | The engram prep table (`engram_prep.bin`, made from the official `engram.py` and tokenizer) and the draft vocabulary the guessing uses. |
| `scripts/` | Settings, host check, model download, tokenizer and engine builds, server install. |
| `host/` | Stable mode: Gen4 links, cards' audio functions kept awake, start checks, watchdog. |
| `server/` | The OpenAI-compatible server (`server.py`, aiohttp), chat page, chat template, systemd unit, the `dsv41` command, the web tests. |
| `docs/` | [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) (every speed-up, in plain words, with its numbers), [STABILITY.md](docs/STABILITY.md), [SOURCE.md](docs/SOURCE.md), [PERFORMANCE-SOURCES.md](docs/PERFORMANCE-SOURCES.md), the speed strategy and scoreboard, and `notes/`, the per-optimization lab notes the engine's comments point to. |

## Not supported yet

- **Images:** Unsloth ships the vision projector (`mmproj`), but the engine does not use it yet.
- **Several conversations at once.** The engine holds one conversation, and other clients wait their turn.
- **Sampling:** temperature and top-p are ignored; answers are always greedy.

## Credits

- **DeepSeek** made the model and the DSpark draft model.
- **Unsloth** made the GGUF conversion (`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`).
- **llama.cpp** supplies the tokenizer. Its CPU run was also the reference our engine was first checked against.

The engine, kernels, server and host work were written in the
[b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab).

## License

Our code and notes are released under the Unlicense (public domain); see [LICENSE](LICENSE). The model weights
are DeepSeek's, under their MIT license, in Unsloth's GGUF conversion. llama.cpp (MIT) is fetched and built by
`scripts/build-tokenizer.sh` and is not included here.
