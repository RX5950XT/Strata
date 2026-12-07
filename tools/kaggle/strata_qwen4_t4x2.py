# Strata on Kaggle "GPU T4 x2": Qwen4-35B-A3B abliterated (SC117) with the DFlash2 drafter and an OpenAI-compatible API.
#
# Use: a Kaggle notebook or script with Accelerator = "GPU T4 x2" and Internet on. Paste this file into one cell
# (or push it with `kaggle kernels push`). Settings are the constants below, or environment variables of the same name.
#
# What it does: finds the GPUs (nvidia-smi), builds strata-q4-lite for their generation (sm_75 on a T4), downloads the
# model from Hugging Face (SC117/Qwen4-35B-A3B-abliterated-Strata) and the DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2,
# packed here into the engine's file), starts Strata's server on 127.0.0.1:8080, sends one test question, then (TUNNEL=1)
# opens a Cloudflare quick tunnel and prints its address and the API key, and keeps the server up for KEEP_ALIVE_HOURS.
#
# Which tier (docs/KAGGLE_T4.md):
#   2+ GPUs -> Balanced (22.6 GB): the trunk and the hot experts on GPU 0, the experts GPU 0 cannot hold on GPU 1, which
#              computes them there (--expert-gpu 1); experts pushed out by a long context are read by GPU 1 from system RAM.
#   1 GPU   -> Compact (11.5 GB) on that card.
import json, os, re, secrets, shutil, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path


def env(name, default):
    v = os.environ.get(name, "")
    if v == "":
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes", "on")
    return type(default)(v)


TIER = env("TIER", "auto")                     # auto | Compact | Balanced
CONTEXT = env("CONTEXT", 204800)               # tokens of context (the engine's limit is 204,800)
VISION = env("VISION", "cpu")                  # cpu (no VRAM) | gpu | off
DFLASH2 = env("DFLASH2", True)                 # the block drafter: greedy output is the same, decoding is faster
TUNNEL = env("TUNNEL", True)                   # Cloudflare quick tunnel (a random https://*.trycloudflare.com address)
KEEP_ALIVE_HOURS = env("KEEP_ALIVE_HOURS", 11.5)
PORT = 8080
WORK = Path(env("WORK", "/tmp/strata"))
FORK = ("https://github.com/RX5950XT/Strata", env("FORK_REV", "main"))
HF_REPO, HF_REV = "SC117/Qwen4-35B-A3B-abliterated-Strata", "9a1cd5b5a7d0df6f1faf4140c79a7abe2ac69304"
DF2_REPO, DF2_REV = "RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
TIERS = {"Compact": "Qwen4-35B-A3B-Compact-abliterated.strata", "Balanced": "Qwen4-35B-A3B-Balanced-abliterated.strata"}
PLE = "Qwen4-35B-A3B-PLE-Q4.gguf"
VISION_FILE = "Qwen4-35B-A3B-Vision.strata"


def sh(cmd, check=True, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.stdout.strip():
        print(r.stdout[-3000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.stdout


def gpus():
    """[(name, MiB, sm)] from nvidia-smi, e.g. ("Tesla T4", 15360, 75)."""
    out = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits")
    found = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and re.fullmatch(r"\d+(\.\d+)?", parts[2]):
            found.append((parts[0], int(float(parts[1])), int(round(float(parts[2]) * 10))))
    if not found:
        raise SystemExit('no NVIDIA GPU found: set Accelerator to "GPU T4 x2"')
    return found


def plan(cards):
    """(tier, extra engine args) for the cards found."""
    tier = TIER if TIER in TIERS else ("Balanced" if len(cards) >= 2 else "Compact")
    return tier, (["--expert-gpu", "1"] if tier == "Balanced" and len(cards) >= 2 else [])


def checkout(url, rev):
    src = WORK / "src"
    if not (src / ".git").is_dir():
        sh(f"git init -q {src} && cd {src} && git remote add o {url}")
    sh(f"cd {src} && git fetch -q --depth 1 o {rev} && git checkout -q -f FETCH_HEAD && git log -1 --format='fork %h %s'")
    return src


def engine(src, sm):
    """strata-q4-lite for this GPU generation (all of its CUDA kernels have an sm_75 path)."""
    b = WORK / f"build-q4lite-sm{sm.replace(';', '-')}"
    exe = b / "strata-q4-lite"
    if not exe.is_file():
        sh(f"cmake -S {src}/engine/src/q4lite -B {b} -G Ninja -DCMAKE_BUILD_TYPE=Release '-DQ4LITE_CUDA_ARCH={sm}' "
           f"-DQ4LITE_VENDORED_ZSTD=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc > {WORK}/cmake.log 2>&1 "
           f"|| (tail -30 {WORK}/cmake.log; exit 1)")
        t = time.time()
        sh(f"cmake --build {b} --target strata-q4-lite -j {os.cpu_count() or 4} > {WORK}/build.log 2>&1 "
           f"|| (grep -E ' error|FAILED' {WORK}/build.log | head -20; exit 1)")
        print(f"engine built in {time.time() - t:.0f} s", flush=True)
    return exe


def download(repo, rev, files, out):
    from huggingface_hub import hf_hub_download
    for f in files:
        t = time.time()
        hf_hub_download(repo, f, revision=rev, local_dir=out)
        print(f"{f}: {time.time() - t:.0f} s", flush=True)


def drafter(src):
    """The DFlash2 drafter in the engine's file (tools/dflash2_pack.py, Q8_0; the same bytes as a local pack)."""
    pack = WORK / "dflash2" / "qwen4-dflash2-q8.pack"
    if not pack.is_file():
        raw = WORK / "dflash2" / "src"
        download(DF2_REPO, DF2_REV, ("model.safetensors", "config.json"), raw)
        sh([sys.executable, str(src / "terminal/tools/dflash2_pack.py"), str(raw / "model.safetensors"), str(raw / "config.json"), str(pack)])
        shutil.rmtree(raw, ignore_errors=True)
    return pack


def tokenizer(src, models):
    """The server's vocab.json / merges.txt from the model's Hugging Face tokenizer (as setup does: strata_tokenizer.extract_hf)."""
    out = WORK / "tok"
    if not (out / "tokenizer" / "vocab.json").is_file():
        sys.path.insert(0, str(src / "terminal" / "tools"))
        sys.path.insert(0, str(src / "terminal"))
        import strata_tokenizer
        from strata_control import qwen4_family
        strata_tokenizer.extract_hf(models / "tokenizer", out, pre=qwen4_family.TOKENIZER_PRE)
        shutil.copy2(models / "tokenizer" / "chat_template.jinja", out / "tokenizer" / "chat_template.jinja")
    return out / "tokenizer"


def api(path, body=None, key="", timeout=900):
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


def ask(name, key, text, max_tokens):
    t = time.time()
    r = api("/v1/chat/completions", {"model": name, "max_tokens": max_tokens, "temperature": 0,
                                     "messages": [{"role": "user", "content": text}]}, key=key)
    tm = r.get("timings") or {}
    n = r.get("usage", {}).get("completion_tokens", 0)
    print("answer:", (r["choices"][0]["message"].get("content") or "")[:600])
    print(f"{n} tokens in {time.time() - t:.1f} s; decode {tm.get('predicted_per_second', 0):.1f} tok/s, "
          f"prompt {tm.get('prompt_per_second', 0):.0f} tok/s", flush=True)


def main():
    if VISION not in ("cpu", "gpu", "off"):
        raise SystemExit("VISION must be cpu, gpu or off")
    WORK.mkdir(parents=True, exist_ok=True)
    cards = gpus()
    tier, eargs = plan(cards)
    sm = ";".join(str(x) for x in sorted({c[2] for c in cards}))      # one build for every GPU generation found
    print(f"{len(cards)} GPU(s): {', '.join(f'{n} {m // 1024} GB sm_{s}' for n, m, s in cards)} -> {tier} {' '.join(eargs)}", flush=True)
    sh(f"df -h {WORK} | tail -1; free -g | head -2", check=False)
    src = checkout(*FORK)
    exe = engine(src, sm)
    models = WORK / "models"
    files = [TIERS[tier], PLE, "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja", "tokenizer/tokenizer_config.json"]
    download(HF_REPO, HF_REV, files + ([VISION_FILE] if VISION != "off" else []), models)
    tok = tokenizer(src, models)
    name = f"qwen4-35b-a3b-{tier.lower()}"
    args = ["--model", str(models / TIERS[tier]), "--ple-gguf", str(models / PLE), "--max-ctx", str(CONTEXT), "--kv", "int8", *eargs]
    if VISION != "off":
        args += ["--vision", str(models / VISION_FILE), "--vision-device", VISION]
    cfg = {"exe": str(exe), "args": args, "cwd": str(src / "terminal"), "tokenizer": str(tok), "model_name": name,
           "arch": "qwen4exp_q4_lite", "log": str(WORK / f"{name}.log"), "port": PORT, "drafting": "off", "parallel": 1,
           "qwen4_mtp_mode": "off", "qwen4_df2_mode": "on" if DFLASH2 else "off"}
    if DFLASH2:
        cfg["qwen4_df2"] = str(drafter(src))
    cfg_path = WORK / f"strata-{name}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    key = api_key()
    srv_log = open(WORK / "server.log", "w")
    proc = subprocess.Popen([sys.executable, str(src / "terminal/serve/server.py"), "--engine", "strata", "--config", str(cfg_path),
                             "--port", str(PORT), "--host", "127.0.0.1"], cwd=src / "terminal",
                            env=dict(os.environ, STRATA_API_KEY=key, CUDA_VISIBLE_DEVICES=",".join(map(str, range(len(cards))))),
                            stdout=srv_log, stderr=subprocess.STDOUT)
    t = time.time()
    wait_ready(proc, key, WORK / "server.log")
    print(f"model loaded in {time.time() - t:.0f} s", flush=True)
    sh(f"grep -E 'experts:|tier:|df2|DFlash2|expert-gpu|peer' {WORK}/{name}.log | tail -12; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv",
       check=False)
    ask(name, key, "用三句話介紹台灣的夜市。", 1500)
    ask(name, key, "Write a Python function that returns the n-th Fibonacci number iteratively. Code only.", 500)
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
