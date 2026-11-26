import base64
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_root")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")

import runpod
import soundfile as sf
import torch

torch.set_float32_matmul_precision("high")

REPO = os.environ.get("VT_REPO", "Adenshepard/markus-voices")
REVISION = os.environ.get("VT_REVISION", "")

STATE = {"warmed": set(), "cache_pulled": set()}


def ssh_for(name, var):
    key = Path(f"/root/.ssh/{name}")
    key.parent.mkdir(parents=True, exist_ok=True)
    raw = os.environ[var].strip()
    key.write_bytes(raw.encode() if raw.startswith("-----") else base64.b64decode(raw))
    key.chmod(0o600)
    return f"ssh -i {key} -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/root/.ssh/vt_known -o BatchMode=yes -o ConnectTimeout=20"


def pull(host, ssh, src, dest, tries=5):
    for attempt in range(tries):
        if subprocess.run(["rsync", "-a", "-e", ssh, f"{host}:{src}", str(dest)]).returncode == 0:
            return True
        time.sleep(2 + attempt * 3)
    if tries > 1:
        raise RuntimeError(f"fetch failed: {src}")
    return False


def cache_name(gpu, batch):
    return f"inductor-{gpu}-v2-b{batch}.tgz"


def pull_cache(batch):
    if batch in STATE["cache_pulled"]:
        return False
    STATE["cache_pulled"].add(batch)
    fname = cache_name(STATE["gpu"], batch)
    dest = Path("/workspace/cache") / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    if pull(STATE["host"], STATE["ssh"], f"cache/gpu/{fname}", dest, tries=1):
        with tarfile.open(dest, "r:gz") as t:
            t.extractall(Path("/tmp"), filter="tar")
        dest.unlink(missing_ok=True)
        return True
    return False


def save_cache(batch):
    try:
        fname = cache_name(STATE["gpu"], batch)
        tar = Path("/workspace/cache") / fname
        tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "w:gz", compresslevel=3) as t:
            if Path("/tmp/torchinductor_root").exists():
                t.add("/tmp/torchinductor_root", arcname="torchinductor_root")
            if Path("/tmp/triton_cache").exists():
                t.add("/tmp/triton_cache", arcname="triton_cache")
        up = ssh_for("vt_cache", "VT_CACHE_KEY")
        done = subprocess.run(["rsync", "-a", "-e", up, str(tar), f"{STATE['host']}:{fname}"]).returncode == 0
        tar.unlink(missing_ok=True)
        print(f"compile cache {fname} {'saved' if done else 'not saved'}", flush=True)
    except Exception as e:
        print(f"compile cache save skipped: {e}", flush=True)


def boot():
    started = time.time()
    w = Path("/workspace")
    w.mkdir(parents=True, exist_ok=True)
    host = f"vtserve@{os.environ['VT_FETCH_HOST']}"
    ssh = ssh_for("vt_fetch", "VT_FETCH_KEY")
    gpu = re.sub(r"[^a-z0-9]+", "-", torch.cuda.get_device_name(0).lower()).strip("-")

    def fetch_hf():
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                REPO,
                revision=REVISION or None,
                local_dir=str(w / "store"),
                allow_patterns=[
                    "mike/model-d1/*",
                    "mike/voice.json",
                    "mike/ref.*",
                    "mike/refs/*",
                    "mike/simrefs/*",
                    "mike/roomtone.wav",
                    "mike-young/*",
                ],
            )
        )

    def fetch_code():
        pull(host, ssh, "code/", w / "vt")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_hf = pool.submit(fetch_hf)
        f_code = pool.submit(fetch_code)
        store = f_hf.result()
        f_code.result()

    sys.path[:0] = ["/opt/dots.tts/src", str(w / "vt")]
    os.chdir(w / "vt")

    from render import Renderer

    vdir = store / "mike"
    s = json.loads((vdir / "voice.json").read_text(encoding="utf-8"))["render"]
    model = vdir / s.get("model", "model-d1")
    refs = sorted(str(p) for p in (vdir / "simrefs").glob("*.wav"))
    STATE["renderer"] = Renderer(
        str(model),
        optimize=s.get("optimize", True),
        speaker_refs=refs,
        sim_weight=s["sim_weight"],
        warmup=False,
        judge_opts={"fast_pitch": bool(s.get("fast_pitch", True))},
    )
    STATE["store"] = store
    STATE["gpu"] = gpu
    STATE["host"] = host
    STATE["ssh"] = ssh
    STATE["boot_seconds"] = round(time.time() - started, 1)
    print(f"shared voice worker booted in {STATE['boot_seconds']}s on {gpu}", flush=True)


def warm_batch(batch, vdir, s, ref):
    if batch in STATE["warmed"]:
        return 0.0
    t0 = time.time()
    hit = pull_cache(batch)
    if batch == 1:
        STATE["renderer"].take("Warmup line.", 0, ref, 1, s.get("guidance", 1.0))
    else:
        from batchgen import warm

        warm(STATE["renderer"].runtime, ref, batch, s.get("guidance", 1.0))
    STATE["warmed"].add(batch)
    elapsed = round(time.time() - t0, 1)
    print(f"warmed batch={batch} in {elapsed}s (cache_hit={hit})", flush=True)
    if not hit and batch in (1, 2):
        save_cache(batch)
    return elapsed


def flac(audio):
    buf = io.BytesIO()
    sf.write(buf, audio, 48000, format="FLAC", subtype="PCM_24")
    return base64.b64encode(buf.getvalue()).decode()


def handler(job):
    inp = job["input"]
    voice = inp.get("voice", "mike")
    text = inp["text"]
    seeds = inp["seeds"]
    settings = inp["settings"]
    if not isinstance(voice, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", voice):
        raise ValueError("invalid voice")
    vdir = STATE["store"] / voice
    if not vdir.is_dir():
        raise ValueError(f"unknown voice: {voice}")
    if settings.get("ref"):
        name = settings["ref"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("ref must be a clip name")
        d = vdir / "refs"
        if not (d / f"{name}.txt").exists():
            from huggingface_hub import hf_hub_download

            for ext in ("wav", "txt"):
                hf_hub_download(REPO, f"{voice}/refs/{name}.{ext}", local_dir="/workspace/refs")
            d = Path("/workspace/refs") / voice / "refs"
        ref = (d / f"{name}.wav", (d / f"{name}.txt").read_text(encoding="utf-8").strip())
    else:
        ref = (vdir / "ref.wav", (vdir / "ref.txt").read_text(encoding="utf-8").strip())
    if settings.get("xvec"):
        ref = (ref[0], "")
    batch = settings.get("batch", 1)
    if not isinstance(batch, int) or not 1 <= batch <= 32:
        raise ValueError("batch must be an int from 1 to 32")
    warm_s = warm_batch(batch, vdir, settings, ref)
    started = time.time()
    r = STATE["renderer"]
    audio, scored, pick = r.best(
        text,
        seeds[0],
        ref,
        len(seeds),
        settings["steps"],
        settings["guidance"],
        settings["target"],
        seeds=seeds,
        batch=batch,
    )
    cold = not STATE.get("served")
    STATE["served"] = True
    out = {
        "audio": flac(audio),
        "pick": pick,
        "scored": json.loads(json.dumps(scored, default=float)),
        "seconds": round(time.time() - started, 2),
        "boot_seconds": round(STATE["boot_seconds"] + warm_s, 1) if cold else round(warm_s, 1),
        "store": "ghcr+hf",
        "gpu": torch.cuda.get_device_name(0),
    }
    if settings.get("all"):
        out["takes"] = [flac(a) for a in r.audios]
    return out


boot()
runpod.serverless.start({"handler": handler})
