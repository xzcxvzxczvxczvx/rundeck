"""Config storage + interactive TUI editor for the `god` CLI.

Single source of truth for every value the tool needs. Values live in `.env`.
The TUI lets the user view/edit each field with current values shown.
"""
import os
import sys
from pathlib import Path

# Block-art and box glyphs need UTF-8; legacy Windows consoles default to cp1252.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import dotenv_values
from rich.align import Align
from rich.console import Console
from rich.text import Text

HERE = Path(__file__).parent
ENV_FILE = HERE / ".env"
console = Console()

# ── theme (monochrome, matches the white GOD wordmark) ──────────────────────
GOLD = "bold white"      # kept name for minimal churn; now white
CRIMSON = "bold red"     # reserved for errors/alerts only
RUNE = "grey70"
SILVER = "grey70"

# Ornate blackletter (figlet "fraktur"), stored as a file to dodge quote escaping.
WORDMARK = (HERE / "wordmark.txt").read_text(encoding="utf-8")

# Vertical gold gradient (top = bright/lit, bottom = deep/shadow) for a 3D feel.
WORDMARK_GRADIENT = [
    "#fff6c9", "#ffefa3", "#ffe680", "#ffd23f", "#f7c21a",
    "#f0b800", "#dba600", "#cc9900", "#b38600", "#9c7400",
    "#856200", "#6b4d00",
]

# Gothic flourishes that frame the wordmark.
FLOURISH_TOP = "✦ ═══════════════════════ ◈ ═══════════════════════ ✦"
FLOURISH_BOT = "╾━━━━━━━━━━━━━━━━━━━━━━━ ◈ ━━━━━━━━━━━━━━━━━━━━━━━╼"


def _wordmark_lines():
    lines = [ln for ln in WORDMARK.split("\n") if ln.strip()]
    width = max(len(ln) for ln in lines)
    return [ln.ljust(width) for ln in lines], width


def _wordmark_text():
    lines, _ = _wordmark_lines()
    t = Text()
    for line in lines:
        t.append(line + "\n", style="bold white")
    return t


def _banner():
    console.print()
    console.print(Align.center(_wordmark_text()))
    console.print()

# Each field: key, label, default, secret?, help, kind, choices
#   kind: "text" | "password" | "select" (fixed choices)
#         | "model" (saved-history list) | "gpu" (live RunPod list)
FIELDS = [
    dict(key="RUNPOD_API_KEY", label="RunPod API key", default="", secret=True, kind="password",
         help="From runpod.io/console/user/settings -> API Keys. Required."),
    dict(key="MODEL", label="Model (HF repo)", default="huihui-ai/Qwen3-32B-abliterated",
         secret=False, kind="model", help="HuggingFace repo of the model to serve."),
    dict(key="HF_TOKEN", label="HuggingFace token", default="", secret=True, kind="password",
         help="Needed for GATED repos (e.g. huihui abliterated models). Get one at "
              "huggingface.co/settings/tokens, and click 'Agree/Access' on the model's HF page first."),
    dict(key="SERVED_MODEL_NAME", label="Served name", default="qwen", secret=False, kind="text",
         help="Short id the client uses to address the model."),
    dict(key="MAX_MODEL_LEN", label="Max context", default="32768", secret=False, kind="text",
         help="Max tokens of context window."),
    dict(key="GPU_MODE", label="GPU selection", default="default", secret=False, kind="select",
         choices=["default", "ask"],
         help="default = always use the saved GPU type below. ask = pick from the live list every launch."),
    dict(key="GPU_TYPE", label="GPU type (default)", default="", secret=False, kind="gpu",
         help="Your default GPU (used when GPU selection = default). Enter your API key first to load the list."),
    dict(key="GPU_COUNT", label="GPU count", default="1", secret=False, kind="text",
         help="Number of GPUs (tensor-parallel)."),
    dict(key="CONTAINER_DISK_GB", label="Container disk GB", default="30", secret=False, kind="text",
         help="Ephemeral container disk."),
    dict(key="VOLUME_GB", label="Cache volume GB", default="80", secret=False, kind="text",
         help="Persistent HF cache so re-launches skip re-download."),
    dict(key="CLOUD_TYPE", label="Cloud type", default="SECURE", secret=False, kind="select",
         choices=["SECURE", "COMMUNITY"], help="SECURE (reliable) or COMMUNITY (cheaper)."),
    dict(key="DUMMY_API_KEY", label="Local API key", default="local-key", secret=False, kind="text",
         help="Shared secret between client and vLLM (any value)."),
]
REQUIRED = {"RUNPOD_API_KEY", "GPU_TYPE"}
PRESETS_FILE = HERE / "presets.json"


def load() -> dict:
    vals = {f["key"]: f["default"] for f in FIELDS}
    if ENV_FILE.exists():
        vals.update({k: v for k, v in dotenv_values(ENV_FILE).items() if v is not None})
    return vals


def save(vals: dict):
    lines = [f"{f['key']}={vals.get(f['key'], f['default'])}" for f in FIELDS]
    ENV_FILE.write_text("\n".join(lines) + "\n")
    for f in FIELDS:                       # make values visible to current process too
        os.environ[f["key"]] = vals.get(f["key"], f["default"])


def missing_required(vals: dict) -> list:
    req = set(REQUIRED)
    if vals.get("GPU_MODE") == "ask":
        req.discard("GPU_TYPE")   # picked at launch, no saved default needed
    return [k for k in req if not vals.get(k)]


def _mask(val, secret):
    if not val:
        return "(empty)"
    if secret:
        return val[:3] + "..." + val[-2:] if len(val) > 6 else "***"
    return val


# ── saved presets (model history) ───────────────────────────────────────────
def load_presets() -> dict:
    import json
    data = {"models": []}
    if PRESETS_FILE.exists():
        try:
            data.update(json.loads(PRESETS_FILE.read_text()))
        except Exception:
            pass
    return data


def save_presets(p: dict):
    import json
    PRESETS_FILE.write_text(json.dumps(p, indent=2))


def remember_model(name: str):
    name = (name or "").strip()
    if not name:
        return
    p = load_presets()
    if name not in p["models"]:
        p["models"].insert(0, name)
        save_presets(p)


# ── live RunPod GPU catalog ─────────────────────────────────────────────────
def fetch_gpu_choices(api_key: str):
    """Return [(id, label)] from RunPod, sorted by VRAM. Raises on failure."""
    import runpod
    runpod.api_key = api_key
    gpus = runpod.get_gpus()
    out = []
    for g in gpus:
        gid = g.get("id") or g.get("displayName")
        mem = g.get("memoryInGb")
        price = g.get("securePrice") or g.get("lowestPrice")
        label = gid
        if mem:
            label += f"  ·  {mem}GB"
        if price:
            label += f"  ·  ${price}/hr"
        out.append((gid, label, mem or 0))
    out.sort(key=lambda x: x[2])
    return [(gid, label) for gid, label, _ in out]


# ── questionary theme (monochrome to match the white wordmark) ───────────────
def _qstyle():
    import questionary
    return questionary.Style([
        ("qmark", "fg:#ffffff bold"),
        ("question", "fg:#ffffff bold"),
        ("pointer", "fg:#ffffff bold"),
        ("highlighted", "fg:#000000 bg:#ffffff bold"),   # selected row inverts
        ("selected", "fg:#ffffff"),
        ("answer", "fg:#bbbbbb"),
        ("separator", "fg:#666666"),
        ("instruction", "fg:#888888"),
        ("text", "fg:#dddddd"),
    ])


def _field(key):
    return next(f for f in FIELDS if f["key"] == key)


def pick_gpu(api_key, current=None):
    """Standalone live GPU picker (used at launch when GPU_MODE == 'ask')."""
    import questionary
    from questionary import Choice, Separator
    style = _qstyle()
    try:
        data = fetch_gpu_choices(api_key)
    except Exception as e:
        console.print(f"[red]Could not fetch GPU list: {e}[/red]")
        return questionary.text("GPU id:", default=current or "", style=style).ask()
    opts = [Choice(label, value=gid) for gid, label in data]
    opts += [Separator(), Choice("✎ type a GPU id manually…", value="__manual__")]
    sel = questionary.select("Pick a GPU for this launch:", choices=opts, style=style).ask()
    if sel == "__manual__":
        return questionary.text("GPU id:", default=current or "", style=style).ask()
    return sel


def run_tui(force=False):
    """Selectable menu editor. Returns vals on save&launch; exits on quit."""
    import questionary
    from questionary import Choice, Separator

    vals = load()
    presets = load_presets()
    remember_model(vals.get("MODEL", ""))
    presets = load_presets()
    gpu_cache = {"list": None, "key": None}
    style = _qstyle()

    while True:
        console.clear()
        _banner()

        miss = missing_required(vals)
        rows = []
        for f in FIELDS:
            disp = _mask(vals.get(f["key"], f["default"]), f["secret"])
            flag = " (required)" if f["key"] in miss else ""
            rows.append(Choice(title=f"{f['label']:<18}  {disp}{flag}", value=f["key"]))
        rows.append(Separator())
        save_title = "Save & launch" if not miss else "Save & launch  (fill required first)"
        rows.append(Choice(title=save_title, value="__save__", disabled=("required" if miss else None)))
        rows.append(Choice(title="Quit", value="__quit__"))

        sel = questionary.select(
            "Settings  —  ↑↓ move · Enter select",
            choices=rows, style=style, qmark="", instruction=" ",
            use_shortcuts=False, use_indicator=False,
        ).ask()

        if sel is None or sel == "__quit__":
            raise SystemExit(0)
        if sel == "__save__":
            save(vals)
            console.print("[white]Saved to .env.[/]")
            return vals

        _edit_field(_field(sel), vals, presets, gpu_cache, style)


def _edit_field(f, vals, presets, gpu_cache, style):
    import questionary
    from questionary import Choice, Separator

    key, kind = f["key"], f["kind"]
    cur = vals.get(key, f["default"])
    console.print(f"[grey70]{f['help']}[/grey70]")

    if kind == "password":
        new = questionary.password(f"{f['label']}:", style=style).ask()
        if new:
            vals[key] = new

    elif kind == "text":
        new = questionary.text(f"{f['label']}:", default=str(cur), style=style).ask()
        if new is not None:
            vals[key] = new

    elif kind == "select":
        choices = [Choice(c, value=c) for c in f["choices"]] + [Choice("← back", value=None)]
        new = questionary.select(f"{f['label']}:", choices=choices, style=style,
                                 default=cur if cur in f["choices"] else None).ask()
        if new is not None:
            vals[key] = new

    elif kind == "model":
        opts = [Choice(m, value=m) for m in presets.get("models", [])]
        opts += [Separator(), Choice("➕ enter a new model…", value="__new__"),
                 Choice("← back", value=None)]
        new = questionary.select("Model (HF repo):", choices=opts, style=style,
                                 default=cur if cur in presets.get("models", []) else None).ask()
        if new == "__new__":
            typed = questionary.text("New HF repo (org/name):", style=style).ask()
            if typed:
                vals[key] = typed.strip()
                remember_model(typed)
                presets.clear(); presets.update(load_presets())
        elif new is not None:
            vals[key] = new

    elif kind == "gpu":
        akey = vals.get("RUNPOD_API_KEY", "")
        if not akey:
            console.print("[red]Enter your RunPod API key first to load GPU types.[/red]")
            questionary.text("(press enter)", style=style).ask()
            return
        if gpu_cache["list"] is None or gpu_cache["key"] != akey:
            try:
                console.print("[grey70]Fetching GPU types from RunPod…[/grey70]")
                gpu_cache["list"] = fetch_gpu_choices(akey)
                gpu_cache["key"] = akey
            except Exception as e:
                console.print(f"[red]Could not fetch GPU list: {e}[/red]")
                gpu_cache["list"] = []
        opts = [Choice(label, value=gid) for gid, label in gpu_cache["list"]]
        opts += [Separator(), Choice("✎ type a GPU id manually…", value="__manual__"),
                 Choice("⟳ refresh list", value="__refresh__"),
                 Choice("← back", value=None)]
        new = questionary.select("GPU type:", choices=opts, style=style).ask()
        if new == "__refresh__":
            gpu_cache["list"] = None
            return _edit_field(f, vals, presets, gpu_cache, style)
        if new == "__manual__":
            typed = questionary.text("GPU id:", default=str(cur), style=style).ask()
            if typed:
                vals[key] = typed.strip()
        elif new is not None:
            vals[key] = new


def ensure_configured():
    """Launch the TUI on first run or when required values are missing."""
    vals = load()
    if not ENV_FILE.exists() or missing_required(vals):
        console.print("[white]First-run setup — let's configure god.[/white]")
        return run_tui()
    save(vals)  # sync into process env
    return vals
