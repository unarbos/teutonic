import os, sys
from pathlib import Path
sys.path.insert(0, "/workspace/teutonic-dashboard-v4")
os.environ["SITE_ENV"] = str(Path.home() / ".secrets/r2-teutonic-site.env")
from site_store import store
bucket, client = store()
mode = sys.argv[1]
if mode == "json":
    body = Path("run10-benchmarks.json").read_bytes()
    client.put_object(Bucket=bucket, Key="run10-benchmarks.json", Body=body, ContentType="application/json; charset=utf-8", CacheControl="no-cache, must-revalidate")
    print("uploaded run10-benchmarks.json", len(body))
elif mode == "index":
    live = client.get_object(Bucket=bucket, Key="index.html")["Body"].read()
    base = Path("live_index_now.html").read_bytes()
    if live != base and b"holdout-benchmarks" not in live:
        sys.exit("live index.html changed since snapshot; not overwriting")
    body = Path("index_bench.html").read_bytes()
    client.put_object(Bucket=bucket, Key="index.html", Body=body, ContentType="text/html; charset=utf-8", CacheControl="no-cache, must-revalidate")
    print("uploaded index.html", len(body))
