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

import runpod
import soundfile as sf
import torch

REPO = os.environ.get("VT_REPO", "Adenshepard/markus-voices")
REVISION = os.environ.get("VT_REVISION", "")
DEFAULT_BATCH = int(os.environ.get("VT_BATCH", "2"))

STATE = {"warmed": set()}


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


def boot():
    started = time.time()
    w = Path("/workspace")
    w.mkdir(parents=True, exist_ok=True)
    host = f"vtserve@{os.environ['VT_FETCH_HOST']}"
    ssh = ssh_for("vt_fetch", "VT_FETCH_KEY")
    gpu = re.sub(r"[^a-z0-9]+", "-", torch.cuda.get_device_name(0).lower()).strip("-")
    gpu_cache_b2 = f"inductor-{gpu}-b2.tar"
    gpu_cache_b1 = f"inductor-{gpu}.tar"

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

    def fetch_code_and_cache():
        (w / "cache").mkdir(exist_ok=True)
        pull(host, ssh, "code/", w / "vt")
        hit_b2 = pull(host, ssh, f"cache/gpu/{gpu_cache_b2}", w / "cache" / "inductor-b2.tar", tries=1)
        hit_b1 = pull(host, ssh, f"cache/gpu/{gpu_cache_b1}", w / "cache" / "inductor-b1.tar", tries=1)
        for name, hit in (("inductor-b2.tar", hit_b2), ("inductor-b1.tar", hit_b1)):
            if hit:
                with tarfile.open(w / "cache" / name) as t:
                    t.extractall(Path("/tmp"), filter="tar")
                (w / "cache" / name).unlink(missing_ok=True)
        return hit_b2, hit_b1

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_hf = pool.submit(fetch_hf)
        f_code = pool.submit(fetch_code_and_cache)
        store = f_hf.result()
        hit_b2, hit_b1 = f_code.result()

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
    STATE["hit_b2"] = hit_b2
    STATE["hit_b1"] = hit_b1

    warm_batch(DEFAULT_BATCH, vdir, s)
    STATE["boot_seconds"] = round(time.time() - started, 1)
    print(f"shared voice worker ready in {STATE['boot_seconds']}s on {gpu}, cache b2={hit_b2} b1={hit_b1}", flush=True)


def save_cache(filename):
    try:
        tar = Path("/workspace/cache") / filename
        tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "w") as t:
            t.add("/tmp/torchinductor_root", arcname="torchinductor_root")
        up = ssh_for("vt_cache", "VT_CACHE_KEY")
        done = subprocess.run(["rsync", "-a", "-e", up, str(tar), f"{STATE['host']}:{filename}"]).returncode == 0
        tar.unlink(missing_ok=True)
        print(f"compile cache {filename} {'saved' if done else 'not saved'}", flush=True)
    except Exception as e:
        print(f"compile cache save skipped: {e}", flush=True)


def warm_batch(batch, vdir, s):
    if batch in STATE["warmed"]:
        return
    if batch == 1:
        STATE["renderer"].runtime.run_warmup()
        STATE["warmed"].add(1)
        if not STATE.get("hit_b1"):
            STATE["hit_b1"] = True
            save_cache(f"inductor-{STATE['gpu']}.tar")
    else:
        from batchgen import warm

        name = s.get("ref")
        d = vdir / "refs"
        if name and (d / f"{name}.txt").exists():
            warm_ref = (d / f"{name}.wav", (d / f"{name}.txt").read_text(encoding="utf-8").strip())
        else:
            warm_ref = (vdir / "ref.wav", (vdir / "ref.txt").read_text(encoding="utf-8").strip())
        warm(STATE["renderer"].runtime, warm_ref, batch, s.get("guidance", 1.0))
        STATE["warmed"].add(batch)
        if batch == 2 and not STATE.get("hit_b2"):
            STATE["hit_b2"] = True
            save_cache(f"inductor-{STATE['gpu']}-b2.tar")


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
    warm_batch(batch, vdir, settings)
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
        "boot_seconds": STATE["boot_seconds"] if cold else 0,
        "store": "ghcr+hf",
        "gpu": torch.cuda.get_device_name(0),
    }
    if settings.get("all"):
        out["takes"] = [flac(a) for a in r.audios]
    return out


boot()
runpod.serverless.start({"handler": handler})
