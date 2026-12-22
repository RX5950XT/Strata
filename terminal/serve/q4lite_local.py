"""fork: a Qwen4-35B-A3B .strata build on a locally built `strata-q4-lite` (engine/src/q4lite), named by a file path in the run config's `exe`.

Upstream 0.2.34 retired that program and runs every tier on the main `strata`. On this fork's PC (RTX 5060 Ti + RTX 3060 Ti, Balanced, 200K, 2026-12-22) the two-card q4-lite with
`--df2` writes about 87 tok/s and the main engine about 33 (it has no two-card path for this model), so a config that names its own q4-lite file keeps it. A `component:` reference is
upstream's business: it is moved to the main engine as upstream does."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from serve import qwen4_kind
from serve.ling32_kind import encode_path, write_images  # noqa: F401 - server.py calls write_images on the kind module

TOP_K_CAP = 64
#: The flags `strata-q4-lite --serve` takes (value flags only). Any other flag is exit 2, so it is dropped with one line.
SERVE_FLAGS = frozenset({
    "--model", "--native", "--ple-gguf", "--max-ctx", "--max-context", "--device", "--gpu", "--expert-gpu", "--chunk", "--max-tokens", "--eos", "--kv", "--vision", "--vision-device",
    "--vision-max-pixels", "--vision-reserve-mib", "--vram-budget", "--vram-reserve", "--ram-reserve-mib", "--ram-budget-mib", "--embed-host", "--mtp", "--df2", "--spec",
    "--cpu-experts", "--cpu-share"})
VISION_FLAGS = ("--vision", "--vision-device", "--vision-max-pixels", "--vision-reserve-mib")
#: Options of the main engine that the app may write into any config: they mean nothing here and go without a line.
QUIET = frozenset({"--spec-min-p", "--conversation-cache-mib", "--ple-io", "--threads", "--no-mmap", "--ple-ram", "--session-save-reclaim", "--parallel", "--batch", "--slots"})
NO_IMAGES_REPLY = "this Qwen4-35B-A3B engine does not read images; send the text of the picture, or start it with its picture reader (--vision)"
_REFUSED = {"logprobs": "logprobs: not supported by the Qwen4-35B-A3B engine yet", "logit_bias": "logit_bias: not supported by the Qwen4-35B-A3B engine yet"}
_READS_PICTURES: dict = {}


def is_exe(exe) -> bool:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower() in ("strata-q4-lite", "strata-q4-lite.exe")


def is_local(cfg) -> bool:
    """The run config names its own strata-q4-lite file (never a `component:` reference)."""
    return isinstance(cfg, dict) and is_exe(cfg.get("exe")) and not str(cfg["exe"]).startswith("component:") and qwen4_kind.is_qwen4(cfg)


def reads_pictures(exe, cfg: dict) -> bool:
    """`exe --features` says vision=1 (no model, no card needed). A program that cannot be asked: False. Asked once per program file."""
    try:
        st = Path(str(exe)).stat()
    except OSError:
        return False
    key = (str(exe), st.st_mtime_ns, st.st_size)
    if key not in _READS_PICTURES:
        from strata_control.childenv import quiet_crash_env
        env = quiet_crash_env(dict(os.environ))
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([*(d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()), env.get(var, "")])
        try:
            done = subprocess.run([str(exe), "--features"], capture_output=True, text=True, errors="replace", timeout=15, env=env)
            _READS_PICTURES[key] = done.returncode == 0 and "vision=1" in done.stdout.split()
        except (OSError, subprocess.SubprocessError) as err:
            print(f"[strata] Qwen4-35B-A3B: {Path(str(exe)).name} --features did not answer ({err}), so pictures are off", file=sys.stderr, flush=True)
            return False
    return _READS_PICTURES[key]


def _known_flags(args: list, say) -> list:
    out, dropped, i = [], [], 0
    while i < len(args):
        a = args[i]
        takes = a in SERVE_FLAGS
        value = args[i + 1:i + 2] if a.startswith("--") and not str((args[i + 1:i + 2] or ["--"])[0]).startswith("--") else []
        if takes or not a.startswith("--"):
            out += [a, *value]
        elif a not in QUIET:
            dropped.append(a)
        i += 1 + len(value)
    if dropped:
        say(f"the engine does not take {', '.join(sorted(set(dropped)))}, so they are left out of its start")
    return out


def _drafter(args: list, cfg: dict, say) -> list:
    """--df2 (the fork's DFlash2 drafter) when its mode is on, else the MTP layer unless drafting is off. Never both."""
    df2_on = str(cfg.get("qwen4_df2_mode") or "off").lower() != "off"
    if df2_on:
        file = cfg.get("qwen4_df2") or (args[args.index("--df2") + 1] if "--df2" in args[:-1] else None)
        if file and Path(str(file)).is_file():
            return [*qwen4_kind._without(args, ("--mtp", "--spec", "--df2")), "--df2", str(file)]
        say(f"the DFlash2 drafter file {file} is not there, so the model starts without it")
    args = qwen4_kind._without(args, ("--df2",))
    if qwen4_kind.draft_layer_off(cfg):
        return qwen4_kind._without(args, ("--mtp", "--spec"))
    mtp = cfg.get("qwen4_mtp")
    if not mtp or "--mtp" in args or str(cfg.get("qwen4_mtp_mode") or "auto").lower() == "off":
        return args
    if Path(str(mtp)).is_file():
        return [*args, "--mtp", str(mtp), "--spec", "2"]
    say(f"the draft layer file {mtp} is not there, so the model starts without it")
    return args


def _reserves(args: list, cfg: dict) -> list:
    """What stays free on a Windows PC: 1536 MB on a display card (WDDM) and a fifth of the RAM. A value in the config stays."""
    from strata_control import conversation_cache_size, qwen4_family
    device = args[args.index("--device") + 1] if "--device" in args[:-1] else None
    out = list(args)
    if "--vram-reserve" not in out:
        out += qwen4_family.vram_reserve_args(cfg.get("backend"), device)
    if "--ram-reserve-mib" not in out and "--ram-budget-mib" not in out and qwen4_kind._is_windows() and not qwen4_kind._guard_off(cfg):
        mib = qwen4_family.qwen4_ram_reserve_mib("work", conversation_cache_size.host_ram_mib()[0] / 1024.0)
        out += ["--ram-reserve-mib", str(mib)] if mib else []
    return out


def _picture_reserve(args: list, cfg: dict) -> list:
    """A card that cannot hold the model and the picture reader together keeps nothing free for the reader (it goes to the card at the first picture if it fits, else the CPU reads it)."""
    from strata_control import qwen4_family, qwen4_fit
    value = {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("--")}
    if "--vision" not in value or "--vision-reserve-mib" in value or value.get("--vision-device") == "cpu":
        return args
    vram = qwen4_family.card_vram_gib(value.get("--device"))
    ctx = value.get("--max-ctx", "")
    why = qwen4_fit.vision_reserve_zero_why(qwen4_family.build_of_config(cfg, args), vram, "cuda", int(ctx) if ctx.isdigit() else None, value.get("--kv", "fp16"), "--mtp" in args)
    return args if why is None else [*args, "--vision-reserve-mib", "0"]


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a `strata-q4-lite --serve` start: the config's, the person's own options over them, only the flags the engine takes."""
    from strata_control import user_args

    def say(text: str) -> None:
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {text}", flush=True)
    args = [str(a) for a in user_args.merge(list(cfg.get("args") or []), user_args.capture(cfg))]
    args = _known_flags(args, say)
    if "--vision" in args and not reads_pictures(exe or cfg.get("exe"), cfg):
        say("this engine reads no pictures, so the model starts for text only")
        args = qwen4_kind._without(args, VISION_FLAGS)
    args = _drafter(args, cfg, say)
    if cfg.get("expert_gpu") and "--expert-gpu" not in args:        # server.py shows the engine main,expert: ordinal 1 is the helper card
        args += ["--expert-gpu", "1"]
    return _picture_reserve(_reserves(args, cfg), cfg)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def sampling_keys(sampling: dict) -> str:
    """The GEN line's keys: temperature, top_p, top_k (at most 64), min_p, the penalties and their window, seed, one image= per picture. Any other key is `ERR unsupported key`."""
    keys = ""
    t, tp, tk, mp, seed = (sampling.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "seed"))
    if _number(t) and float(t) > 0.0:
        keys += f" temperature={float(t)!r}"
    if _number(tp) and float(tp) < 1.0:
        keys += f" top_p={float(tp)!r}"
    if _number(tk) and int(tk) >= 0:
        keys += f" top_k={int(tk) if 1 <= tk <= TOP_K_CAP else TOP_K_CAP}"
    if _number(mp) and 0.0 < float(mp) <= 1.0:
        keys += f" min_p={float(mp)!r}"
    penalties = ""
    for word, key, neutral in (("repetition_penalty", "penalty_repeat", 1.0), ("frequency_penalty", "penalty_freq", 0.0), ("presence_penalty", "penalty_present", 0.0)):
        v = sampling.get(word)
        if _number(v) and float(v) != neutral:
            penalties += f" {key}={float(v)!r}"
    if penalties:
        window = sampling.get("penalty_last_n")
        keys += penalties + f" penalty_last_n={int(window) if _number(window) and window > 0 else 64}"
    if _number(seed) and int(seed) > 0:
        keys += f" seed={int(seed)}"
    return keys + "".join(" image=" + encode_path(p) for p in sampling.get("strata_hy4_images") or [])


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "q4s_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(_REFUSED["logprobs"])
    if isinstance(req, dict) and req.get("logit_bias"):
        raise ValueError(_REFUSED["logit_bias"])
