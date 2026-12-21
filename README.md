# Qwen-on-RunPod coding session

Rent a cloud GPU on **RunPod**, serve an **abliterated Qwen3-32B** (refusal-removed) coding
model with **vLLM**, and drop into a terminal coding session (**opencode**) wired to it — then
tear the GPU down so you stop paying. One command up, one command down.

```
python gpu.py up      # rent GPU -> serve model -> open coding session
python gpu.py down    # terminate the GPU  ** stops billing **
```

## Setup (once)

```
pip install -e .          # installs the `god` command + python deps
```

Then just run:

```
god
```

On first run, `god` **bootstraps itself**:
- installs **opencode** (the terminal client) via npm if it's missing, and
- opens an interactive **config TUI** so you can fill in each value (paste your
  `RUNPOD_API_KEY`, pick the model/GPU, etc.). Get the key from
  https://www.runpod.io/console/user/settings → API Keys.

(You need Node.js/npm installed for the opencode step: https://nodejs.org/)

Re-edit settings any time with `god config`.

## Use

| Command | What it does |
|---|---|
| `god`          | First run: install deps + config TUI. Then: create pod, wait for model, launch opencode. |
| `god config`   | Open the config TUI to edit any value. |
| `god status`   | Shows the tracked pod, endpoint, and a billing reminder. |
| `god code`     | Re-launch opencode against an already-running pod. |
| `god down`     | **Terminates the pod. Always run this when done — GPUs bill per second.** |

First `up` can take 5–15 min (downloading the 32B weights). The `VOLUME_GB` cache means later
launches are faster.

## Why these choices
- **opencode, not Claude Code** — opencode speaks the OpenAI-compatible API natively, so it
  talks to Qwen with no proxy. Claude Code only speaks Anthropic's API.
- **vLLM `--guided-decoding-backend outlines`** — forces valid tool-call JSON even though
  abliteration makes the model's formatting sloppy.

## Swapping things
- **Cheaper GPU:** in `.env` set an AWQ quant (e.g. an `...-AWQ` repo) + `GPU_TYPE=NVIDIA RTX A6000`.
- **More reliable tool calls:** set `MODEL=Qwen/Qwen3-Coder-30B...` (non-abliterated). Most
  *coding* tasks never trigger refusals, so abliteration is often unnecessary for the agent.
- **aider instead of opencode:** point it with
  `aider --openai-api-base $OPENAI_BASE_URL --openai-api-key $OPENAI_API_KEY --model openai/qwen`.
- **Claude Code (hacky):** run `claude-code-router` translating Anthropic→`$OPENAI_BASE_URL`,
  then set `ANTHROPIC_BASE_URL` to the router. Expect occasional tool-format breakage.

## Cost warning
A rented GPU keeps billing until terminated. `python gpu.py down` is the only thing that stops
the meter — closing opencode does **not**.
