#!/usr/bin/env python3
"""Pull benchmark results from the key-free benchmark pod and publish run10-benchmarks.json.
Runs on the shared box under PM2, which already holds the site publishing credentials."""
import hashlib, io, json, os, subprocess, sys, tarfile, time, datetime
from pathlib import Path

ROOT = Path("/workspace/teu109-holdout")
os.chdir(ROOT)
SSH = ["ssh", "-p", "41099", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
       "-o", "UserKnownHostsFile=/home/box/.lium/known_hosts/0f54ec19-a72a-4dc9-abe6-348a5f8a611d",
       "-o", "ForwardAgent=no", "root@5.227.60.102"]
REMOTE = r"""cd /root/bench && python3 -c '
import glob, tarfile, sys, json
files = sorted(glob.glob("results/*.json") + glob.glob("lmeval/**/results_*.json", recursive=True))
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as t:
    for f in files:
        try:
            data = open(f, "rb").read()
            json.loads(data)
        except Exception:
            continue
        info = tarfile.TarInfo(f); info.size = len(data)
        t.addfile(info, __import__("io").BytesIO(data))
'"""
STATE = ROOT / "publish_sync_state.json"

def log(*a):
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), *a, flush=True)

def sync(force=False):
    p = subprocess.run(SSH + [REMOTE], capture_output=True, timeout=120)
    if p.returncode:
        raise RuntimeError("ssh pull failed: " + p.stderr.decode(errors="replace")[-500:])
    got = {}
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as t:
        for m in t.getmembers():
            name = m.name
            if not m.isfile() or ".." in Path(name).parts or name.startswith("/"):
                continue
            data = t.extractfile(m).read()
            json.loads(data)
            parts = Path(name).parts
            if parts[0] == "results" and len(parts) == 2:
                dest = ROOT / "pod_results" / parts[1]
            elif parts[0] == "lmeval":
                dest = ROOT / "pod_results" / Path(*parts)
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.read_bytes() != data:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data); tmp.replace(dest)
            got[name] = hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()
    prev = json.loads(STATE.read_text()) if STATE.exists() else {}
    if not force and prev.get("digest") == digest:
        return False
    tmpout = ROOT / "run10-benchmarks.next.json"
    subprocess.run([sys.executable, str(ROOT / "build_payload.py"), str(ROOT / "pod_results"), str(tmpout)], check=True, timeout=60)
    data = json.loads(tmpout.read_text())
    if prev.get("epochs") and not set(prev["epochs"]).issubset({h["epoch"] for h in data["history"]}):
        raise RuntimeError("refusing to publish: would drop previously published epochs")
    tmpout.replace(ROOT / "run10-benchmarks.json")
    subprocess.run([sys.executable, str(ROOT / "publish_site.py"), "json"], check=True, timeout=120)
    STATE.write_text(json.dumps({"digest": digest, "epochs": [h["epoch"] for h in data["history"]]}))
    log("published epochs", [h["epoch"] for h in data["history"]])
    return True

if __name__ == "__main__":
    if "--loop" in sys.argv:
        first = True
        while True:
            try:
                sync()
            except Exception as e:
                log("error:", repr(e))
            time.sleep(120)
    else:
        sync(force="--force" in sys.argv)
