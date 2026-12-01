# Strata on Kaggle "GPU T4 x2": Inkling-2-Mini Uncensored with an OpenAI-compatible API.
#
# Use: a Kaggle notebook or script with Accelerator = "GPU T4 x2" and Internet on. Paste this file into one cell
# (or push it with `kaggle kernels push --accelerator NvidiaTeslaT4`). Settings are the constants below, or
# environment variables of the same name.
#
# What it does: finds the GPUs (nvidia-smi), builds the engine for their generation (sm_75 on a T4), downloads the
# model from Hugging Face, starts Strata's server on 127.0.0.1:8080, sends one test question, then (TUNNEL=1) opens a
# Cloudflare quick tunnel and prints its address and the API key, and keeps the server up for KEEP_ALIVE_HOURS.
#
# Which engine (measured on Kaggle 2x T4, docs/KAGGLE_T4.md; plan() picks it from the GPUs found):
#   2+ GPUs, SQ-10 / SQ-15 -> this fork's engine: model on GPU 0, global attention K/V and the experts GPU 0 cannot
#            hold on GPU 1 (--kv-gpu 1, --expert-gpu auto), DSpark drafter. SQ-15 decodes 1.8-2.0x the layer split
#            at a 1K prompt, 1.06x at 32K.
#   2+ GPUs, SQ-20 -> upstream Strata's engine, layers split over the two cards (--gpus 2 --layer-split auto); with
#            1,058 experts on GPU 1 the fork still decodes slower (23 vs 30 tok/s at a 1K prompt, 19 vs 25 at 32K).
#   1 GPU -> this fork's engine on that card; the experts it cannot hold stay in system RAM.
import json, os, re, secrets, shutil, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path


def env(name, default):
    v = os.environ.get(name, "")
    if v == "":
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes", "on")
    return type(default)(v)


MODEL = env("MODEL", "SQ-10")                  # SQ-10 (10.5 GB) | SQ-15 (14.3 GB) | SQ-20 (19.3 GB)
CONTEXT = env("CONTEXT", 131072)               # tokens of context
TUNNEL = env("TUNNEL", True)                   # Cloudflare quick tunnel (a random https://*.trycloudflare.com address)
KEEP_ALIVE_HOURS = env("KEEP_ALIVE_HOURS", 11.5)
PORT = 8080
WORK = Path(env("WORK", "/tmp/strata"))
FORK = ("https://github.com/RX5950XT/Strata", env("FORK_REV", "b023cf5428964def2f8fb6caa99e675d46a2da46"))
UPSTREAM = ("https://github.com/Niko1221/Strata", "8db8753d55850a1e36cf61db19faf8f08fa90f30")   # 0.2.23
HF_REPO, HF_REV = "RX5950XT/Inkling-2-Mini-Uncensored-Strata", "03f8c823971cf7fe5e22c32ba047bc72bce962ed"

MODELS = ("SQ-10", "SQ-15", "SQ-20")
FORK_2GPU = ["--kv", "fp8", "--kv-gpu", "1", "--chunk", "2048"]     # experts GPU 0 cannot hold go to GPU 1 (--expert-gpu auto)
FORK_1GPU = ["--kv", "fp8", "--chunk", "2048"]                       # one card: extra experts stay in system RAM
UPSTREAM_2GPU = ["--kv", "fp8", "--gpus", "2", "--layer-split", "auto"]


def gpus():
    """[(name, MiB, sm)] from nvidia-smi, e.g. ("Tesla T4", 15360, 75)."""
    out = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits")
    found = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and re.fullmatch(r"\d+(\.\d+)?", parts[2]):
            found.append((parts[0], int(float(parts[1])), int(round(float(parts[2]) * 10))))
    if not found:
        raise SystemExit("no NVIDIA GPU found: set Accelerator to \"GPU T4 x2\"")
    return found


def plan(model, cards):
    """(engine source, engine args, server drafting) for this model on the cards found."""
    if len(cards) >= 2:
        if model == "SQ-20":
            return "upstream", UPSTREAM_2GPU, "off"
        return "fork", FORK_2GPU, "dspark"
    return "fork", FORK_1GPU, "dspark"


def sh(cmd, check=True, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.stdout.strip():
        print(r.stdout[-3000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.stdout


def checkout(name, url, rev):
    src = WORK / f"src-{name}"
    if not (src / ".git").is_dir():
        sh(f"git init -q {src} && cd {src} && git remote add o {url}")
    sh(f"cd {src} && git fetch -q --depth 1 o {rev} && git checkout -q -f FETCH_HEAD")
    return src


def engine(name, src, sm):
    """strata-inkling for this GPU generation: on a T4 (sm_75) a prebuilt one from an attached Kaggle input
    (bin-<name>/strata-inkling), else built here (85 s on Kaggle)."""
    for p in sorted(Path("/kaggle/input").glob(f"*/bin-{'up' if name == 'upstream' else name}/strata-inkling")) if sm == "75" else []:
        dst = WORK / f"bin-{name}" / "strata-inkling"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst); dst.chmod(0o755)
        print("prebuilt engine:", p, flush=True)
        return dst
    b = WORK / f"build-{name}-sm{sm.replace(';', '-')}"
    exe = b / "strata-inkling"
    if not exe.is_file():
        sh(f"cmake -S {src}/engine/src/inkling2 -B {b} -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON "
           f"'-DSTRATA_INK_CUDA_ARCHS={sm}' -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc > {WORK}/cmake-{name}.log 2>&1")
        t = time.time()
        sh(f"cmake --build {b} --target strata-inkling -j {os.cpu_count() or 4} > {WORK}/build-{name}.log 2>&1 "
           f"|| (grep -E ' error|FAILED' {WORK}/build-{name}.log | head -20; exit 1)")
        print(f"engine built in {time.time() - t:.0f} s", flush=True)
    return exe


def download(model_file):
    from huggingface_hub import hf_hub_download
    out = WORK / "models"
    for f in (model_file, "chat_template.jinja", "tokenizer.json"):     # the .strata files carry no tokenizer
        t = time.time()
        hf_hub_download(HF_REPO, f, revision=HF_REV, local_dir=out)
        print(f"{f}: {time.time() - t:.0f} s", flush=True)
    return out / model_file


def api(path, body=None, key="", timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, key, log, minutes=30):
    for _ in range(minutes * 12):
        if proc.poll() is not None:
            print(Path(log).read_text(errors="replace")[-4000:])
            raise SystemExit(f"server exited with {proc.returncode}")
        try:
            states = [m.get("status", {}).get("value") for m in api("/v1/models", key=key, timeout=5).get("data", [])]
            if "loaded" in states:
                return
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit("the model did not load in time")


def reachable(url, log, proc, seconds=150):
    """cloudflared prints the address before the tunnel is registered and before its DNS name resolves; wait until a request
    through it gets any HTTP answer (401 without the key counts)."""
    end = time.time() + seconds
    while time.time() < end and proc.poll() is None:
        if "Registered tunnel connection" in log.read_text(errors="replace"):
            try:
                urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers={"User-Agent": "strata-check"}), timeout=10)
                return True
            except urllib.error.HTTPError:
                return True
            except Exception:
                pass
        time.sleep(10)
    return False


def tunnel():
    cf = WORK / "cloudflared"
    if not cf.is_file():
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        cf.chmod(0o755)
    for attempt in range(3):                                     # a quick tunnel sometimes fails to come up on the first try
        path = WORK / f"cloudflared-{attempt}.log"
        proc = subprocess.Popen([str(cf), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                                stdout=open(path, "w"), stderr=subprocess.STDOUT)
        for _ in range(90):
            time.sleep(2)
            found = [u for u in re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", path.read_text(errors="replace"))
                     if not u.startswith("https://api.")]
            if found and reachable(found[-1], path, proc):
                return found[-1]
            if found or proc.poll() is not None:
                break
        proc.kill()
        print(f"the quick tunnel did not come up (try {attempt + 1}):", path.read_text(errors="replace")[-800:], flush=True)
    return None


def api_key():
    try:
        from kaggle_secrets import UserSecretsClient          # Add-ons -> Secrets -> STRATA_API_KEY keeps the key across runs
        return UserSecretsClient().get_secret("STRATA_API_KEY")
    except Exception:
        return os.environ.get("STRATA_API_KEY") or "sk-" + secrets.token_urlsafe(24)


def main():
    if MODEL not in MODELS:
        raise SystemExit(f"MODEL must be one of {list(MODELS)}")
    WORK.mkdir(parents=True, exist_ok=True)
    cards = gpus()
    kind, eargs, drafting = plan(MODEL, cards)
    sm = ";".join(str(x) for x in sorted({c[2] for c in cards}))      # one build for every GPU generation found
    print(f"{len(cards)} GPU(s): {', '.join(f'{n} {m // 1024} GB sm_{s}' for n, m, s in cards)} -> {kind} engine {' '.join(eargs)}", flush=True)
    repo = checkout("fork", *FORK)                                   # the server always comes from this fork
    src = repo if kind == "fork" else checkout("upstream", *UPSTREAM)
    exe = engine(kind, src, sm)
    model = download(f"Inkling-2-Mini-Uncensored-{MODEL}.strata")
    tok = WORK / "tokenizer" / MODEL
    if not (tok / "vocab.json").is_file():                            # the server's own converter (HF tokenizer.json -> vocab/merges)
        sys.path.insert(0, str(repo / "terminal" / "tools"))
        import inkling_tokenizer
        inkling_tokenizer.convert_files(model.parent / "tokenizer.json", model.parent / "chat_template.jinja", tok)
        if not (tok / "vocab.json").is_file():
            raise SystemExit(f"tokenizer conversion wrote no vocab.json in {tok}")
    name = f"inkling-2-mini-uncensored-{MODEL.lower()}"
    log = WORK / f"{name}.log"
    cfg = {"exe": str(exe), "args": ["--native", str(model), "--max-context", str(CONTEXT), *eargs],
           "cwd": str(repo / "terminal"), "tokenizer": str(tok), "model_name": name, "arch": "inkling2_loop",
           "log": str(log), "port": PORT, "drafting": drafting, "parallel": 1}
    cfg_path = WORK / f"strata-{name}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    key = api_key()
    srv_log = open(WORK / "server.log", "w")
    proc = subprocess.Popen([sys.executable, str(repo / "terminal/serve/server.py"), "--engine", "strata", "--config", str(cfg_path),
                             "--port", str(PORT), "--host", "127.0.0.1"], cwd=repo / "terminal",
                            env=dict(os.environ, STRATA_API_KEY=key, CUDA_VISIBLE_DEVICES=",".join(map(str, range(len(cards))))),
                            stdout=srv_log, stderr=subprocess.STDOUT)
    t = time.time()
    wait_ready(proc, key, WORK / "server.log")
    print(f"model loaded in {time.time() - t:.0f} s", flush=True)
    t = time.time()
    r = api("/v1/chat/completions", {"model": name, "max_tokens": 1500, "temperature": 0,
                                     "messages": [{"role": "user", "content": "用三句話介紹台灣的夜市。"}]}, key=key)
    dt, n = time.time() - t, r.get("usage", {}).get("completion_tokens", 0)
    print("test answer:", r["choices"][0]["message"].get("content", "")[:800])
    print(f"{n} tokens in {dt:.1f} s ({n / max(dt, 1e-9):.1f} tok/s, thinking included)", flush=True)
    url = tunnel() if TUNNEL else None
    print("\n==== Strata is serving ====")
    print("base_url:", (url or f"http://127.0.0.1:{PORT}") + "/v1")
    print("model:   ", name)
    print("api_key: ", key)
    print("===========================\n", flush=True)
    if KEEP_ALIVE_HOURS <= 0:
        return proc, url, key, name
    end = time.time() + KEEP_ALIVE_HOURS * 3600
    while time.time() < end and proc.poll() is None:
        time.sleep(300)
        print(time.strftime("%H:%M"), "server up", flush=True)
    proc.terminate()


if __name__ == "__main__":
    main()
