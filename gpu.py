#!/usr/bin/env python3
"""One-command RunPod GPU lifecycle for serving an abliterated Qwen3-32B and
dropping into a terminal coding session (opencode).

Usage:
    python gpu.py up        # rent GPU -> serve model -> launch coding session
    python gpu.py status    # show current pod + endpoint
    python gpu.py code      # (re)launch the coding session against a live pod
    python gpu.py down      # terminate pod  ** stops billing **
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests
import runpod
from dotenv import load_dotenv

import config as cfgmod

HERE = Path(__file__).parent
STATE_FILE = HERE / ".runpod_state.json"
RUNTIME_ENV = HERE / ".env.runtime"

load_dotenv(HERE / ".env")


def ensure_deps():
    """Install anything missing the first time `god` runs."""
    # opencode (the terminal client) — installed via npm if absent.
    if not shutil.which("opencode"):
        npm = shutil.which("npm")
        if not npm:
            print("[!] Node/npm not found — install Node.js, then re-run `god`.")
            print("    https://nodejs.org/  (opencode is needed for the coding session)")
        else:
            print("[*] Installing opencode (one-time)...")
            subprocess.run([npm, "i", "-g", "opencode-ai"], check=False)


def cfg(key, default=None, required=False):
    val = os.getenv(key, default)
    if required and not val:
        sys.exit(f"[!] Missing required config: {key} (set it in .env)")
    return val


def _api_key():
    runpod.api_key = cfg("RUNPOD_API_KEY", required=True)


def _save_state(data):
    STATE_FILE.write_text(json.dumps(data, indent=2))


def _load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def _endpoint(pod_id):
    # RunPod exposes http ports via a per-pod proxy hostname.
    return f"https://{pod_id}-8000.proxy.runpod.net"


# ── commands ────────────────────────────────────────────────────────────────
def cmd_up(args):
    _api_key()
    state = _load_state()
    if state.get("pod_id"):
        print(f"[i] Pod {state['pod_id']} already tracked. Run `down` first to replace it.")
    else:
        model = cfg("MODEL", required=True)
        served = cfg("SERVED_MODEL_NAME", "qwen")
        max_len = cfg("MAX_MODEL_LEN", "32768")
        dummy_key = cfg("DUMMY_API_KEY", "local-key")

        # GPU: either the saved default, or pick from the live list this launch.
        if cfg("GPU_MODE", "default") == "ask":
            gpu_type = cfgmod.pick_gpu(cfg("RUNPOD_API_KEY", required=True), cfg("GPU_TYPE", ""))
            if not gpu_type:
                sys.exit("[!] No GPU selected.")
        else:
            gpu_type = cfg("GPU_TYPE", required=True)

        # Args passed to the vllm/vllm-openai entrypoint (OpenAI-compatible server).
        #  --enforce-eager: skips CUDA-graph capture, which OOMs at warmup when the
        #    weights+KV reservation leaves no spare VRAM (the real boot crash).
        #  --gpu-memory-utilization 0.90: leaves headroom; 32k KV still fits on 80GB.
        #  --trust-remote-code: required by the huihui abliterated repo.
        docker_args = (
            f"--model {model} "
            f"--served-model-name {served} "
            f"--max-model-len {max_len} "
            f"--gpu-memory-utilization {cfg('GPU_MEM_UTIL', '0.90')} "
            f"--enforce-eager "
            f"--trust-remote-code "
            f"--enable-auto-tool-choice "
            f"--tool-call-parser hermes "
            f"--port 8000 "
            f"--api-key {dummy_key} "
            f"--tensor-parallel-size {cfg('GPU_COUNT', '1')}"
        )

        # HF token for gated repos (huihui abliterated models are gated).
        pod_env = {}
        hf_token = cfg("HF_TOKEN", "")
        if hf_token:
            pod_env["HF_TOKEN"] = hf_token
            pod_env["HUGGING_FACE_HUB_TOKEN"] = hf_token

        print(f"\n[*] Renting {cfg('GPU_COUNT','1')}x '{gpu_type}' and serving {model} ...")
        pod = runpod.create_pod(
            name="qwen-coder",
            image_name="vllm/vllm-openai:latest",
            gpu_type_id=gpu_type,
            cloud_type=cfg("CLOUD_TYPE", "SECURE"),
            gpu_count=int(cfg("GPU_COUNT", "1")),
            container_disk_in_gb=int(cfg("CONTAINER_DISK_GB", "30")),
            volume_in_gb=int(cfg("VOLUME_GB", "80")),
            volume_mount_path="/root/.cache/huggingface",
            ports="8000/http",
            docker_args=docker_args,
            env=pod_env or None,
        )
        state = {"pod_id": pod["id"], "endpoint": _endpoint(pod["id"])}
        _save_state(state)
        print(f"[+] Pod created: {pod['id']}")

    _wait_for_ready(state)
    cmd_code(args)


def _wait_for_ready(state, timeout=1800):
    base = state["endpoint"]
    dummy_key = cfg("DUMMY_API_KEY", "local-key")
    print(f"[*] Waiting for vLLM at {base} ... (model load can take 5-15 min)")
    deadline = time.time() + timeout
    headers = {"Authorization": f"Bearer {dummy_key}"}
    while time.time() < deadline:
        try:
            r = requests.get(f"{base}/v1/models", headers=headers, timeout=10)
            if r.status_code == 200 and r.json().get("data"):
                print("[+] Model is live.                          ")
                RUNTIME_ENV.write_text(
                    f"OPENAI_BASE_URL={base}/v1\n"
                    f"OPENAI_API_KEY={dummy_key}\n"
                )
                return
        except requests.RequestException:
            pass
        print("    ... still warming up", end="\r")
        time.sleep(15)
    sys.exit("[!] Timed out waiting for the model. Check the RunPod dashboard logs.")


def _write_opencode_config(base_url, api_key, served):
    """Write the live endpoint into opencode's GLOBAL config so it works from any
    folder (opencode searches relative to cwd, not this project). Merge to avoid
    clobbering the user's other opencode settings."""
    cfg_path = Path.home() / ".config" / "opencode" / "opencode.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text())
        except Exception:
            data = {}
    data.setdefault("$schema", "https://opencode.ai/config.json")
    data.setdefault("provider", {})
    data["provider"]["qwen-runpod"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Qwen on RunPod",
        "options": {"baseURL": base_url, "apiKey": api_key},
        "models": {
            served: {
                "name": "Qwen3-32B (abliterated)",
                "limit": {"context": 32768, "output": 8192},
            }
        },
    }
    data["model"] = f"qwen-runpod/{served}"
    cfg_path.write_text(json.dumps(data, indent=2))
    print(f"[*] Wrote opencode config -> {cfg_path}")


def cmd_code(args):
    if not RUNTIME_ENV.exists():
        sys.exit("[!] No live endpoint. Run `python gpu.py up` first.")
    env = dict(os.environ)
    for line in RUNTIME_ENV.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    served = cfg("SERVED_MODEL_NAME", "qwen")
    base_url = env.get("OPENAI_BASE_URL", "")
    api_key = env.get("OPENAI_API_KEY", "local-key")

    _write_opencode_config(base_url, api_key, served)

    exe = shutil.which("opencode")
    if not exe:
        print("[!] opencode not found on PATH.")
        print("    Install it: npm i -g opencode-ai   (see README)")
        print(f"    Endpoint is ready at: {env['OPENAI_BASE_URL']}  (model: {served})")
        return
    print(f"[*] Launching opencode against {env['OPENAI_BASE_URL']} (model: {served})")
    # On Windows, npm installs opencode as a .cmd/.ps1 shim — CreateProcess can't exec
    # those directly, so run via the shell. Use the full resolved path either way.
    use_shell = sys.platform == "win32" and exe.lower().endswith((".cmd", ".bat", ".ps1"))
    if use_shell:
        subprocess.run(f'"{exe}"', env=env, cwd=os.getcwd(), shell=True)
    else:
        subprocess.run([exe], env=env, cwd=os.getcwd())


def cmd_status(args):
    state = _load_state()
    if not state.get("pod_id"):
        print("[i] No pod tracked. Run `python gpu.py up`.")
        return
    _api_key()
    pod = runpod.get_pod(state["pod_id"])
    print(json.dumps({"tracked": state, "runpod": pod}, indent=2))
    print("\n[$] Reminder: a rented GPU bills per second until you run `python gpu.py down`.")


def cmd_down(args):
    state = _load_state()
    pid = state.get("pod_id")
    if not pid:
        print("[i] No pod tracked; nothing to terminate.")
        return
    _api_key()
    runpod.terminate_pod(pid)
    STATE_FILE.unlink(missing_ok=True)
    RUNTIME_ENV.unlink(missing_ok=True)
    print(f"[+] Terminated pod {pid}. Billing stopped.")


def _notify(title, message):
    """Terminal bell + a non-blocking desktop popup (Windows)."""
    try:
        sys.stdout.write("\a")           # bell
        sys.stdout.flush()
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            safe = message.replace("'", "")
            ttl = title.replace("'", "")
            ps = ("Add-Type -AssemblyName System.Windows.Forms;"
                  f"[System.Windows.Forms.MessageBox]::Show('{safe}','{ttl}')")
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden",
                              "-Command", ps],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            pass


def cmd_watch(args):
    """Poll the tracked pod and notify when the container runtime comes up."""
    state = _load_state()
    pid = state.get("pod_id")
    if not pid:
        sys.exit("[!] No tracked pod. Start one with `god up`.")
    _api_key()
    print(f"[*] Watching pod {pid} — will notify when the runtime is up. (Ctrl+C to stop)")
    last = None
    while True:
        try:
            pod = runpod.get_pod(pid)
        except Exception as e:
            print(f"[!] poll error: {e}")
            time.sleep(10)
            continue
        status = (pod.get("desiredStatus") or "?").upper()
        rt = pod.get("runtime") or {}
        ports = rt.get("ports") or []
        up = rt.get("uptimeInSeconds") is not None or bool(ports)

        phase = ("EXITED" if status == "EXITED"
                 else "runtime up" if up
                 else "provisioning / pulling image")
        if phase != last:
            print(f"    [{phase}]  status={status}")
            last = phase

        if status == "EXITED":
            _notify("god — pod stopped", f"Pod {pid} EXITED before the runtime came up.")
            print("[!] Pod exited. Check RunPod console logs.")
            return
        if up:
            _notify("god — GPU ready", "Container runtime is UP. Pod is running.")
            print(f"[+] Container runtime is UP for pod {pid}.")
            return
        time.sleep(10)


def _fmt_uptime(secs):
    if not secs:
        return "-"
    h, m = divmod(int(secs) // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def cmd_pods(args):
    """List every pod on the account (running + stopped) and let you kill any."""
    import questionary
    from rich import box
    from rich.table import Table
    from config import console, _qstyle

    _api_key()
    try:
        pods = runpod.get_pods()
    except Exception as e:
        sys.exit(f"[!] Could not fetch pods: {e}")

    if not pods:
        print("[i] No pods on your account. Nothing is billing.")
        return

    tracked = _load_state().get("pod_id")
    table = Table(box=box.SIMPLE_HEAVY, title="RunPod — all pods", title_style="bold white",
                  header_style="bold white")
    table.add_column("#", justify="right", style="grey70")
    table.add_column("Status")
    table.add_column("Name")
    table.add_column("GPU")
    table.add_column("Uptime")
    table.add_column("$/hr", justify="right")
    table.add_column("Pod ID", style="grey70")

    rows = []
    running = 0
    for i, p in enumerate(pods, 1):
        status = (p.get("desiredStatus") or "?").upper()
        machine = p.get("machine") or {}
        gpu = machine.get("gpuDisplayName") or p.get("gpuTypeId") or "?"
        cnt = p.get("gpuCount") or 1
        rt = p.get("runtime") or {}
        up = _fmt_uptime(rt.get("uptimeInSeconds"))
        cost = p.get("costPerHr")
        is_run = status == "RUNNING"
        running += is_run
        s_disp = "[bold green]RUNNING[/]" if is_run else f"[grey50]{status}[/]"
        name = p.get("name", "")
        if p.get("id") == tracked:
            name += " [cyan](this app)[/]"
        gpu_disp = f"{cnt}x {gpu}" if cnt and int(cnt) > 1 else gpu
        table.add_row(str(i), s_disp, name, gpu_disp, up,
                      f"${cost}" if cost else "-", p.get("id", "?"))
        rows.append(p)

    console.print(table)
    msg = f"[bold]{running} running[/]" if running else "[dim]none running[/]"
    console.print(f"  {len(pods)} pod(s) total · {msg} · "
                  "[dim]running pods bill until terminated; stopped pods still bill for storage[/]")

    if not sys.stdout.isatty():
        return
    picks = questionary.checkbox(
        "Select pods to TERMINATE (space to mark, enter to confirm; none = exit):",
        choices=[questionary.Choice(
            f"{('RUNNING' if (p.get('desiredStatus') or '').upper()=='RUNNING' else (p.get('desiredStatus') or '?'))}"
            f"  ·  {p.get('name','')}  ·  {p.get('id')}", value=p.get("id"))
            for p in rows],
        style=_qstyle()).ask()

    if not picks:
        print("Nothing terminated.")
        return
    confirm = questionary.confirm(f"Terminate {len(picks)} pod(s)? This stops billing and is permanent.",
                                  default=False, style=_qstyle()).ask()
    if not confirm:
        print("Cancelled.")
        return
    for pid in picks:
        try:
            runpod.terminate_pod(pid)
            print(f"[+] Terminated {pid}")
            if pid == tracked:
                STATE_FILE.unlink(missing_ok=True)
                RUNTIME_ENV.unlink(missing_ok=True)
        except Exception as e:
            print(f"[!] Failed to terminate {pid}: {e}")


def main():
    p = argparse.ArgumentParser(prog="god", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    for name in ("up", "status", "code", "down", "config", "pods", "watch"):
        sub.add_parser(name)
    args = p.parse_args()
    if not args.cmd:           # bare `god` -> bring everything up and start coding
        args.cmd = "up"

    try:
        if args.cmd == "config":
            cfgmod.run_tui(force=True)
            return
        if args.cmd == "up":
            ensure_deps()                  # auto-install missing tools
            cfgmod.ensure_configured()     # TUI on first run / missing required values
            load_dotenv(HERE / ".env", override=True)

        {"up": cmd_up, "status": cmd_status, "code": cmd_code,
         "down": cmd_down, "pods": cmd_pods, "watch": cmd_watch}[args.cmd](args)
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(130)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(130)
