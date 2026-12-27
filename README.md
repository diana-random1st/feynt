# Feynt

Local language models on Apple Silicon at 2.7x the speed of plain decoding: a small drafter
model pulls a feint, proposing a whole block of tokens at once, and the large one confirms
them in a single pass. Hence the name.

The app lives in the menu bar. Inside it there is a chat, a first-run wizard, an
OpenAI-compatible server, and MCP and A2A endpoints so other agents can use the local model. The engine runs **inside the app** through MLX Swift: no Python,
no child process, nothing to install beforehand.

## Install

```sh
brew tap diana-random1st/feynt https://github.com/diana-random1st/feynt.git
brew install --cask diana-random1st/feynt/feynt
```

The tap uses an explicit repository URL because the cask lives alongside the app
in this repository. If Homebrew asks you to trust it, run
`brew trust diana-random1st/feynt` and repeat.

The project moved from `random1st/feynt` to `diana-random1st/feynt`. The old repository
now contains a link here. For an existing Homebrew installation, add the new tap above
and run `brew reinstall --cask diana-random1st/feynt/feynt`.

The app is signed with a Developer ID and notarised by Apple, and both the app and the DMG
carry their own ticket, so the first launch needs no network round trip and no manual
quarantine dance. macOS 14 or newer.

## Where the speed comes from

Decoding is bound by reading the weights rather than by arithmetic: one token costs a full
sweep over the weights it reads. Verifying a block of drafted tokens reads those same weights **once**, so
throughput follows how many drafts survive verification.

The MTP head built into the model drafts one token at a time and lands 2.3–2.6 accepted
tokens per round. [DFlash 2](https://github.com/random1st/dflash-swift) proposes a whole
block in one forward pass and lands 4.1–5.7 on the same model. The output is still the large
model's own: it confirms every token.

For that to pay off, verifying a block has to cost about what verifying a single token
costs. On stock MLX kernels it does not: a quantised matmul re-reads the weights per row,
and a forward on eight rows cost 3.07 forwards on one. A kernel built on `simdgroup_matrix`
reads and dequantises each weight group once for the whole block, and those same eight rows
cost **1.51**. That is what makes the full block worth drafting, and it is worth **1.45x**
end to end on the same hardware and prompt.

A round also used to wait on itself. Between drafting and verifying, the CPU stopped until
the GPU had finished the draft — a sync that existed only to time the phase for the log, since
nothing on the CPU reads the draft. Queuing it instead lets the CPU build the verify while the
GPU still drafts: **+8%** on an agent-shaped prompt (92.0 → 99.6 tok/s) and **+15%** on short
code (194.2 → 224.1), with the same output token for token.

The second source of pauses is prefill rather than generation: every turn of a conversation
re-sends the whole history, and the model used to re-read all of it. The state of recent
prompts now stays in memory, and the second turn reuses **1024 of 1042** prompt tokens:
prefill is 28 times faster than cold, and the answer is identical to the character.

## Models

Two tiers: one strong model for the work itself, and two small fast ones for what an agent
hands off — plus the previous generation, for machines where the default does not fit.
Every candidate was run against its own plain decode, warm, and keeps a drafter only where
speculation speeds it up.

| Model | On disk | Decode, M3 Max | For |
|---|---:|---:|---|
| Qwen4-35B-A3B Uncensored | 33.9 GB | ~100 tok/s, 63-83 at 53k | the default: code, agent work, up to 128k tokens |
| Qwen4-35B-A3B pi | +27.5 MB | ~5% below the default | the same weights with harness-hub's pi adapter: agent work in pi or `feynt`, fewer output tokens |
| Qwen3.6-35B-A3B Uncensored | 19.6 GB | 106-109 tok/s, 225-230 on code with its drafter | code and agent work where Qwen4 does not fit; low-memory mode |
| Qwen3.8-27B, four rows | 16 GB | 35-40 tok/s with DFlash 2 | careful prose; NVIDIA draft and pi adapter variants |
| Neutrino-2 | 5.0 GB | 90-144 tok/s, 75 on Russian | code and agent work on a 16-24 GB Mac; text only, own licence |
| Qwen3.5-4B | 3.0 GB | 108-121 tok/s | summaries and logs within 8 GB, up to 56k tokens |
| Qwen3.5-2B | 1.7 GB | 241 tok/s | summarise, extract JSON, classify |

### Qwen4-35B-A3B Uncensored

[OpenUncensored's weights](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored):
Qwen4-35B-A3B with the refusal directions ablated from the residual writers of layers 8-33,
everything else byte-identical to Qwen's. Their card, on 100 held-out harmful prompts:
refusals 97 → 2 with thinking off, 99 → 1 with it on; MMLU 70.0% → 71.3%. The 4-bit MLX
conversion is [Chungulus's](https://huggingface.co/Chungulus/Qwen4-35B-A3B-Uncensored-MLX-4bit).
On Qwen's own agent benchmarks the stock Qwen4 leads Qwen3.8-27B by a wide margin —
DeepSWE 61.8 against 42.2, Terminal Bench 21.2 against 5.6 — and a MoE that reads ~3B of
its 35B parameters per token decodes several times faster than the dense 27B.

Its drafter is the stock model's own MTP head (544 MB, from
[Unsloth's conversion](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)): the decoder
verifies the head's next token in the same step as the current one, so the reply stays the
plain decode's token for token. Head on against off through the app, counter-ordered:
prose and new code +13-17% (130.7 → 150.7 tok/s at 300 tokens), recorded agent turns +6.5%.
Where the drafts miss the rounds rest: a Russian plan that keeps half of them runs 2-3%
slower, a Chinese reply that keeps few 4-7% slower over its first 200 tokens and 2% over
1,200. `FEYNT_METAL_HEAD=0` switches the head off.

A separate block drafter does not pay. RadixArk's DFlash 2 drafter for Qwen4 works here,
and loses: 400 tokens, plain against speculative, prose 115 / 86 tok/s, an agent prompt 103 / 84, a
25k-token prompt 99 / 84; only long code gains, 131 against 115. Below ~1.75 accepted
tokens a round the generator decodes plainly, and each of those steps still pays for the
drafter's context.

### The small ones

**Qwen3.5-2B** is the one to hand small agent jobs to: summarise, extract, classify, look
something up with the read-only tools. 1.7 GB, and the fastest model here — 241 tok/s on
a short prompt, 123 on a 36k-token log, 77 at 100k, where the Qwen3.6 35B-A3B MoE managed 48-53 on an
8k-token summary. On an agent-shaped check — a value found with `read_file`, a file found
with `grep`, JSON pulled out of a message, five lines classified — it got all four right,
as did Qwen3.5-4B and that MoE; LFM2.5-8B-A1B returned nothing on the last two. Capped at
120,000 tokens, which keeps it under 8 GB (6.7 GB at 100k).

**Qwen3.5-4B** is for summaries, log digging and long documents on a machine that has to
keep its memory for something else: the whole process, weights and context, stays under
8 GB. 3 GB of weights, vision in the checkpoint, and three layers of four on linear
attention, so a long log costs about 75 MB per thousand tokens.

| Context | Footprint | Decode | Reading the prompt |
|---:|---:|---:|---:|
| short | 4.2 GB | 108-121 tok/s | — |
| 36k | 6.3 GB | 72 | 1060 |
| 55k | 7.6 GB | 57 | 895 |

A request is capped at 56,000 tokens, prompt and reply together; past that it is refused
with the numbers rather than allowed to spend the budget. It is not the fast option: on a
36k-token log a 35B-A3B MoE (Qwen3.6) decoded 56-58 tok/s, and Qwen3.5-9B, measured for this slot,
only 31-47 — a dense model reads all its weights for every token, the MoE about 3B of 35B.
It runs without a drafter: the 9B's accepted 1.6-1.8 tokens a round on summaries and slowed
them down.

### The previous generation

For a machine that has no room for Qwen4's 34 GB. These left the catalog on 2026-12-07 and
came back on 2026-12-17: without them there was nothing between Qwen4 and the 4B. Their
numbers were measured in October and November, before the Metal decoder, on an M3 Max.

**Qwen3.6-35B-A3B Uncensored**, 19.6 GB, is the one to pick: the same kind of MoE as the
default, 106-109 tok/s plain and 225-230 on code with its DFlash 2 drafter (2.1x, 9.27
tokens accepted a round), which is faster on code than Qwen4. It is also the only model the
low-memory mode runs.

**Qwen3.8-27B**, 16 GB, is dense and slow next to either MoE: 14.6-18.6 tok/s plain, 35-40
with DFlash 2. Four rows share two copies of the weights — the uncensored one, and the
stock one with DFlash 2, with NVIDIA's 4B draft (about 12% faster on prose, slower on code),
or with harness-hub's pi adapter for the pi coding agent.

### Neutrino-2

[Fermion Research's](https://fermionresearch.com/research/neutrino-2/) 26B MoE packed into 4.8 GB,
for Macs with no room for a 35B: a 6.4 GB process, 26 of 30 tasks on feynt-agent-bench against
26-28 for Qwen4-35B. MLX cannot read its weights, so Fermion's Metal library runs them and Feynt
does the rest: prompt, sampling, drafts, thinking budget, prefix cache. Drafting for
itself, it decodes at 90-144 tok/s on an M3 Max; prompts are read at 640 tok/s, and a tool list
and system message read once are kept on disk, so 4,200 tokens come back in 0.18 s after a
restart. No images and no response schemas. Needs macOS 15.
The first load after an install takes about 25 s while macOS compiles the kernels; later ones about 1 s.

Powered by Neutrino, Fermion Research. The weights and the library are under the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md):
free for people, research and organisations under US$1M in revenue and funding (commercial use
there needs a free registration); larger organisations need a commercial licence. Check that your
use fits before downloading.

### Low-memory mode

Settings → Memory → Low-memory mode keeps **Qwen3.6-35B-A3B** within 4 or 8 GB: the core
of the model (1.4 GB) stays resident and the routed experts are read from the SSD as the
router picks them, on Feynt's own Metal kernels (the approach of
[TurboFieldfare](https://github.com/drumih/turbo-fieldfare)). Text only, prompts up to 8k
tokens, greedy, the same output as the MLX engine. Measured with the page cache warm:
about 36 tok/s at 4 GB (3.2-3.5 GB footprint) and 50 at 8 GB. Prompts are still read a
token at a time, 12-35 tok/s, so a long prompt takes a while.

Earlier drops — Ornith-1.5-35B-A3B, Qwen3-Coder-Next, LFM2.5-8B-A1B, the 3.5 generation on
DFlash 1 — and every measurement behind them are in this file's history. A model the catalog
dropped stays on disk until it is deleted from the model window, under *No longer offered*.

Weights that are already on disk are found before the app offers to download anything.
Models live in `~/Library/Application Support/Feynt/models`.

## What it does

- First-run wizard: memory and disk check, then a model choice with the one that fits this Mac first, then a download of whatever
  is missing with progress in bytes actually written.
- Menu bar: state, live tok/s, accepted tokens per round, the port and a copy-URL button,
  load and unload, re-download, chat, log, idle timeout.
- Chat with streaming and a separate collapsible reasoning area, a model switcher and an
  unload button in its top bar. Images attach with the paperclip or by dropping them on the
  message field.
- Model tools, read-only on purpose: `read_file`, `list_files` and `grep` inside a folder you
  pick, and `web_fetch` for public pages. Nothing writes or runs — a local model is not
  trusted with that, and in agent mode nobody is there to approve it. The folder is the
  boundary (symlinks are resolved before the check), credential locations such as `~/.ssh`,
  `~/.aws` and `.env` files are refused in any folder, and `web_fetch` refuses loopback,
  private and link-local addresses, on every redirect too. At most six calls per answer.
  The chat has a **Tools** toggle and a folder menu; each call shows as a row you can open.
- Idle unload: the references to the weights are dropped, the MLX cache is cleared and the
  memory goes back to the system. The timeout runs from a minute to an hour, or off.
- Memory: MLX's cache of freed buffers is capped at 1 GB. Uncapped, one 36k-token prompt
  left the process at 93 GB, 89 of it cache; capped, 6.3 GB, at the same speed.
- Prefix cache: recent conversations stay warm, capped at 12 GB, and the system prompts of
  the last two agents on top. The memory is spent on purpose, so that the same prefill is
  never paid for twice. Every request logs a `plain:` line with how much of its prompt came
  from the cache, which is how a client that busts it gets noticed.
- Prompt cache on disk (Qwen4): the same snapshots are kept in
  `~/Library/Caches/com.random1st.feynt/prompts`, so a conversation read once is not read
  again after an idle unload or a restart. At most 10 GB or a quarter of the free space,
  whichever is less; what a week has not used is removed. The files hold what the
  conversation said, in a form only this model reads, and are readable by your account only.
  Settings turns it off.
- Update checks: shortly after launch and once a day Feynt asks GitHub for the latest
  release, and if it is newer says so — a system notification once per version, and an
  "Update available" item at the top of the menu. It does not replace itself: Feynt is a
  Homebrew cask, and an app that swapped its own bundle would leave Homebrew believing the
  old version is installed. Update with `brew upgrade --cask feynt`. The one request carries
  nothing but the app's version in its User-Agent; "Check for updates automatically" in the
  menu turns it off, and "Check for Updates…" asks on demand.
- Model downloads over ranged requests, 8 MB chunks, eight in flight: 45 MB/s against the
  4 MB/s of a single-stream client. An interrupted download resumes, a rejected chunk is
  retried, and a file appears under its real name only once it is whole.

## Server

It comes up with the model, listens on loopback only and has no third-party HTTP
dependencies. Requests are served strictly one at a time, because the GPU is not shared.

| Method | Path | What it does |
|---|---|---|
| POST | `/v1/chat/completions` | a plain answer, or SSE when `stream: true` |
| POST | `/v1/messages` | the same, in Anthropic's Messages format |
| POST | `/v1/messages/count_tokens` | an estimate of the request's input tokens |
| GET | `/v1/models` | the model list |
| GET | `/health` | `ok` / `loading` / `no_model` / `error` |
| POST | `/load` | start loading a model (`model` optional) and answer at once |
| GET | `/metrics` | requests, tokens, speed, accepted tokens per round |

`messages`, `tools`, `max_tokens`, `stream`, `temperature`, `reasoning_effort` and
`chat_template_kwargs.enable_thinking` are honoured; unknown fields are ignored.
`reasoning_effort` takes `low`, `high` or `xhigh` on Qwen4 (`medium` reads as `high`, `none`
and `minimal` turn reasoning off); reasoning is paid for out of `max_tokens`. Message
content may be a string or a list of typed parts, `image_url` parts included (see
[Vision](#vision)). Reasoning arrives separately, in `reasoning_content`.

Tool calls are OpenAI-shaped in both directions: `tools` go in, `tool_calls` come back on
the assistant message, and a `tool` message carries the result of one. Every model in the
catalog speaks `xml_function` (`<tool_call><function=…><parameter=…>`); the dialect is
resolved from the checkpoint's chat template after loading, so a client never sees protocol
text in the answer.

```sh
curl http://127.0.0.1:19234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"hello"}],"max_tokens":256}'
```

`/v1/messages` speaks Anthropic's Messages API on the same engine, prefix cache and tool-call
parser, so Claude Code and the Anthropic SDKs need no translating proxy. Any model name a
client sends, `claude-*` included, is answered by the model selected in Feynt; `x-api-key`
is accepted and not checked. `system`, text, base64 images, `tool_use`, `tool_result`,
`tools` with `input_schema`, `tool_choice: none`, `stop_sequences` and `stream` are honoured.
`thinking` turns reasoning on or off, and its `budget_tokens` picks the level: up to 4,096
is `low`, up to 16,384 `high`, above that `xhigh`. Earlier thinking blocks sent back are
not replayed to the model, and `usage` reports prompt tokens the prefix cache served as
`cache_read_input_tokens`. `count_tokens` estimates at four characters a token.

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:19234 ANTHROPIC_API_KEY=local claude
```

The listener stays up when the idle timeout unloads the weights, and a completion request
loads them again on demand.

Speculation runs under greedy decoding; a request with `temperature > 0`, and every request
to a model without a drafter, is served by the plain path, which keeps a prefix cache of
its own. That is what makes pi usable on Qwen4: pi's system prompt is 53k tokens, and
re-reading it cost every turn about a minute. Now a turn costs its new tokens - a fix-the-
test task went from seven minutes to 74 s cold and 16 s once the system prompt is cached.
The plain loop snapshots at the end of the system prompt, at the start of the newest
message (pi drops a note it injects into the first request, which otherwise missed every
second turn), a few tokens short of the end, and after the reply.

A request carrying `tools` used to take the MLX path too, which cost it the prefix cache — the expensive half of an agent's turn, since every step re-sends
the whole conversation. The speculative loop now decodes tool calls itself, so the same
3187-token conversation re-sent costs 1.00s instead of 2.96s. The trade is that a block of
16 drafted tokens does not pay for itself at the ~1.6 acceptance a tool-carrying prose
request sees: sustained decode drops from 64-68 to 47-49 tok/s, so the change wins up to
roughly 500 generated tokens per turn and draws level past that. An agent's turns are far
shorter than that.

## Vision

Every model in the catalog reads images: in the chat (the paperclip, or drop a picture on
the message field), over the OpenAI endpoint as `image_url` parts, through MCP `generate`
as `images: [{data, mimeType}]`, and over A2A as a `raw` part with an image `mediaType`.
Images go inline, base64. A URL to an image is refused rather than fetched, because a
server that fetches what a client names can be pointed at the local network.

The checkpoints carry a vision tower that a text-only load skips. Feynt loads it on the
first request that carries an image (0.9 s on Qwen4-35B-A3B), next to the resident text
model, and points the vision model's language-model weights at the text
model's own arrays, so vision costs the tower alone — 0.9 GB on Qwen4-35B-A3B, 0.67 GB on
the 4B. The text model itself is left as it was, so text keeps its speed.

## MCP and A2A

The same listener on `127.0.0.1:19234` speaks two agent protocols, so another agent can
use the local model without being configured as an OpenAI client.

**MCP** — `POST /mcp`, revision 2026-07-28, with the `initialize` handshake of earlier
revisions answered too, since most hosts in use still open with it. Four tools:
`list_models` (what is downloaded, loaded and active), `load_model`, `unload_model`, and
`generate` (a prompt, an optional system prompt and model, an answer). `generate` lets the
model use the tools above: `workspace` names the folder it may read, `tools: false` turns
them off; the calls it made come back in `structuredContent.toolCalls`.

What `generate` takes from an agent, beyond the prompt:

- `files` — paths Feynt reads itself and puts in front of the prompt (text), or sends to
  the vision tower (images, recognised by their bytes). The contents never pass through
  the calling agent's context, and a small model gets the material up front instead of
  having to decide to look for it. Absolute paths, or relative to `workspace`; credential
  locations are refused as everywhere else.
- `json_schema` — a JSON Schema the answer must follow, enforced token by token with the
  grammar mask from [mac-mlx](https://github.com/magicnight/mac-mlx) (Apache 2.0, vendored in
  `Sources/Feynt/Vendor/MacMLXConstraint`). The parsed value comes back in
  `structuredContent.json`. Such a request decodes without speculation.
- A model that cannot answer from what it was given replies `INSUFFICIENT: …`, and the
  result says `insufficient: true`, so a missing fact is not dressed up as an answer.

Every result reports `usage` — prompt and generated tokens, seconds, time to first token,
tok/s — in `structuredContent`, and as a one-line second content block, so the answer
itself stays exactly what the model wrote. A client that sends a `progressToken` gets the
result as an SSE stream with progress notifications: about once a second while tokens
arrive, and every ten seconds while a long prompt is being read, so a slow local answer
does not trip the caller's timeout. `list_models` says what each model is for, its size,
context, and whether it reads images or speculates. Downloading is
deliberately not a tool: a model is 16–20 GB, which is not something an agent should start
without being asked.

Settings → Server → **Connect agents** registers it with Claude Code, Codex or Grok in one
click, through each agent's own CLI (user scope). By hand:

```sh
claude mcp add --scope user --transport http feynt http://127.0.0.1:19234/mcp
codex mcp add feynt --url http://127.0.0.1:19234/mcp
grok mcp add --scope user --transport http feynt http://127.0.0.1:19234/mcp
```

**A2A** — agent card at `/.well-known/agent-card.json`, JSON-RPC at `POST /a2a`, protocol
1.0: `SendMessage`, `SendStreamingMessage`, `GetTask`, `CancelTask`. Messages that share a
`contextId` continue one conversation. `metadata.model` picks the model (`qwen4-uncensored`,
`small`, `tiny`); without it the active one answers. `metadata.workspace` and
`metadata.tools` do what they do for MCP `generate`. `CancelTask` stops the
generation itself — the next request is answered as on an idle machine — rather than only
marking the task.

Both are checked against their official clients: MCP with the Python SDK 2.3.0 over both
the current and the handshake path, A2A with `a2a-sdk` 1.2.2 with and without streaming.
Both refuse a request whose `Origin` is a website rather than this machine, which is what
keeps a page in a browser from driving them through DNS rebinding. Generation on either
waits its turn behind the OpenAI endpoint: there is one GPU.

## The `feynt` command

A coding agent for the terminal, on the model the app has loaded. Homebrew links it; from
a DMG install it is `/Applications/Feynt.app/Contents/MacOS/feynt-cli`.

```sh
cd my-project
feynt                                   # a session in this folder
feynt -p "the tests fail, fix them"     # one task, the answer on stdout
```

It reads, searches, edits files and runs shell commands in the folder it was started in.
Reads are free. An edit or a command is shown first and waits for `y`, `n` or `a` (yes to
that kind for the rest of the session); `--auto edits` and `--auto all` skip the question.
Without a terminal to ask and without `--auto`, nothing is changed.

Every shell command runs under `sandbox-exec`, approved or not: it can write only inside
the folder and the temporary directories, cannot read `~/.ssh`, `~/.aws` and the other
credential directories, and reaches the internet but not the sockets of tmux, Docker or
the ssh agent. `--no-network` at start or `/network off` in a session closes the internet
too, so that a model talked into something by what it read has nowhere to send the
folder; a command that needed it is told so, and tells you. It cannot start a launchd
job, open an application, send an Apple event, change a preference, attach a debugger to
another process or write the clipboard, it has no terminal to type into, and a job it
leaves in the background is killed when the command ends. It cannot move the folder. File tools refuse paths outside the folder, credential files such
as `.env`, and anything inside `.git`. A command can write in the `.git` of the folder's own
repository, and of none elsewhere, and there only what
committing, branching, merging and rebasing write: not the config, hooks or anything else,
so `git init`, `git clone`, `git config` and `git remote add` are yours to run. A tool
that keeps a cache in your home folder cannot write it there. A command sees your
environment variables, as any command you run does.

The sandbox limits what a command reaches while it runs. It guards against a model that
was talked into something by a file it read; it is not a wall against code written to
break out, and it says nothing about the folder afterwards. What the agent wrote there - a
Makefile, a test, a bare repository in a subfolder that git would take its config from -
runs unsandboxed when you or your tools run it later, so read the changes as you would a
stranger's pull request. `git config --global safe.bareRepository explicit` closes the
last of those.

Its tools run in the `feynt` process and talk to the app over `/v1/chat/completions`, so
the model is loaded once and the prefix cache is shared. The system prompt and six tools
take about 1,000 tokens: on Qwen4 a fix-the-failing-test task takes about 6 s with the
model warm. An interactive session has the app load the model and prefill that prompt
while the first message is typed, so the first request starts from the cache. The agent reasons at the `low` level, which takes it fewer requests than none: `--think off`, `high` or
`xhigh` at start, or `/think <level>` in a session, changes it. `--timing`, `--model`, `--port` and
`--max-turns` are in `feynt --help`. The prompt edits like a shell's: the arrow keys move
in the line and recall earlier ones. A model that goes round in a cycle, making calls it
has already made and getting the results they had, is told so after two such calls in a row and stopped after two more tries. One that
runs command after command once its changes are made, looking for a way to check them where
none works, is told to finish after four commands and stopped after eight. A turn stopped
that way, or at `--max-turns`, gets one more request that asks for an answer with what
the model already knows; a tool call made in it is not run.

The first message of a session carries the list of files in the folder, or of its folders
when there are more than 150 files, with the functions and types the source files define
and the line of each (Swift, Python, JavaScript, TypeScript, Go, Rust, Java and Kotlin; the
files the task mentions come first, up to 6,000 characters). A source file longer than 200
lines is read as its first 200 and an outline of the rest, unless the model asks for lines.
After an edit the model is shown where else the functions and types it changed are used. The model gets its own earlier reasoning back with
each request, so it does not plan the task again after every tool result; any client can
do the same by sending `reasoning_content` on assistant messages. After a command it is
shown what the command changed in the files it knows, and an edit whose old text is off
only by its indent is applied when exactly one place matches.

Beyond the six tools it has its own files, under its own names: AGENTS.md, CLAUDE.md and
`~/.claude/skills` are written for large cloud models, and a model this size does worse
with them than without.

- **Instructions.** `~/.feynt/FEYNT.md`, then every `FEYNT.md` from the repository root
  down to the folder, go into the system prompt; the nearest comes last.
- **Skills.** `~/.feynt/skills/<name>/SKILL.md` and `.feynt/skills/<name>/SKILL.md`, with
  `name` and `description` in the front matter. The prompt lists them; the `skill` tool
  loads one when a task needs it. A project skill replaces a user skill of the same name.
- **MCP.** The servers in Feynt's settings (`mcp.json`) start with the session and their
  tools are offered as `server__tool`; a call to a server not marked as trusted is
  approved like a command. `--mcp-config <file>` uses another file, `--no-mcp` none.
- **Web.** `web_fetch` reads a public page, never an address on this machine or its
  network, and follows `/network` like shell commands. `web_search` is offered when
  `BRAVE_SEARCH_API_KEY` or `FEYNT_SEARXNG_URL` (a SearXNG instance) is set.
- **Images.** `read_file` on a PNG, JPEG, GIF or WebP hands the picture to a model that
  reads images.
- **Hooks.** `~/.feynt/hooks.json` and `.feynt/hooks.json` run commands at
  `SessionStart`, and before (`PreToolUse`) and after (`PostToolUse`) the tool calls
  their `matcher` names. A hook reads the event as JSON on stdin and runs in the sandbox;
  exit 2 before a call stops it and tells the model why. A project's hooks run only after
  you approve that file as it is, once.
- **Long sessions.** At three quarters of the model's context window the older part of the
  conversation is replaced by a summary the model writes; `/compact` does it at once and
  `--context <tokens>` sets another window.
- **Sessions.** Each session is saved in `~/.feynt/sessions` after every task.
  `feynt --resume` continues this folder's last one, `--resume <id>` a named one, and
  `/sessions` lists them.

## Diagnosing a download

```sh
/Applications/Feynt.app/Contents/MacOS/Feynt --download qwen4-uncensored
```

This runs the wizard's download inside the real bundle and prints the endpoint, the pinned
commit, the bytes as they arrive and the reason if it stops. Model ids are `qwen4-uncensored`,
`small` and `tiny`.

## Building from source

```sh
./package-app.sh release     # build/Feynt.app
./release.sh 0.4.4           # signed DMG, notarised, ticket attached
```

macOS 14+ on Apple Silicon. The resolved MLX dependency requires Swift tools 6.3
with experimental C generation support. The app and embedded product were verified
with Xcode 27.2 and Swift 6.4.2. Dependencies are fetched from the network, including
[DFlashKit](https://github.com/random1st/dflash-swift) and a fork of `mlx-swift-lm` with the
two patches the drafter needs: hidden states tapped from several layers, and rollback of the
recurrent state after a partial accept.

### Embed the inference engine

The root package exports `FeyntInference` for macOS 14+ on Apple Silicon. Import
it and create a `StreamingInferenceV1` with a memory budget in bytes. Load an
existing local Qwen3.6-35B-A3B checkpoint, then call `generate(requestID:turns:options:)`
and consume its text, reasoning, proposed tool calls, and completion events.
Call `cancel(requestID:)` to stop a request and `unload()` to release the model.
The host owns execution and authorization of proposed tool calls.

This product runs the same greedy, SSD-streaming Metal backend as the app's
low-memory mode. It supports an 8192-token context and compiles its Metal kernels
at runtime. It currently covers text generation, including reasoning and tool
calls. Vision, structured output, sampling, DFlash, and AnyS1 are outside this
product's capabilities.

Pin Feynt by Git revision and keep the host's `Package.resolved` in source control.
The app's patched MLX and DFlash dependencies still use branches. A semver
release of this package requires versioned dependencies through that graph.

Signing is ad-hoc by default. For a distributable build:

```sh
FEYNT_SIGN_IDENTITY="Developer ID Application: …" ./package-app.sh release
```

Tests come in two kinds. `FEYNT_TESTS=1 swift test` checks, without a model and in under a second, what
decides what a model may touch: the folder boundary, credential locations, private
addresses, globs and the tool-call budget. None of it touches MLX, which from a SwiftPM test
run would not find its metallib. The variable keeps the test target out of a
release build, which Xcode otherwise compiles differently, 13 MB larger.

`Tests/e2e` drives a running Feynt over HTTP: both protocols, the official MCP and A2A
clients, the model's tools, and that a cancelled or abandoned request frees the GPU. It loads
and unloads models, so point it at a copy rather than the Feynt you use:

```sh
FEYNT_URL=http://127.0.0.1:19235 FEYNT_MODEL=qwen4-uncensored \
    uv run --with pytest --with mcp --with a2a-sdk pytest Tests/e2e
```

## Architecture

`InferenceEngine` is the seam between the interface and whatever turns the weights.
`DFlashEngine` implements it through DFlashKit; `MLXEngine` remains the fallback for the
cases speculation does not cover yet. The weights are loaded once and handed between them,
because nobody needs a second copy of the weights.

## Credits

The method and the drafter are not mine. DFlash comes from
[z-lab](https://github.com/z-lab/dflash) ("DFlash: Block Diffusion for Flash Speculative
Decoding", Chen et al., arXiv:2602.06036, MIT); the DFlash 2 components are from
[sglang](https://github.com/sgl-project/sglang) (Apache 2.0); the checkpoints are published
by Inco AI (Apache 2.0); and this port was written against
[mlx-dspark](https://github.com/ARahim3/mlx-dspark) (MIT), whose `small_m_qmm` kernel it
also carries. See the [NOTICE](https://github.com/random1st/dflash-swift/blob/main/NOTICE)
in DFlashKit for the full attribution.
