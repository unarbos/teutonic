#!/usr/bin/env bash
# usage: fetch_ckpt.sh <prefix> <destdir>
set -euo pipefail
PREFIX="$1"; DEST="$2"
BASE="https://data.teutonic.ai/$PREFIX"
mkdir -p "$DEST"
curl -sf "$BASE/checkpoint_manifest.json" -o "$DEST/checkpoint_manifest.json"
python3 -c "import json;print('\n'.join(f['path'] for f in json.load(open('$DEST/checkpoint_manifest.json'))['files']))" > "$DEST/.files"
cat "$DEST/.files" | xargs -P 8 -I{} sh -c 'f="$1"; [ -s "'"$DEST"'/$f" ] || curl -sf --retry 5 -o "'"$DEST"'/$f" "'"$BASE"'/$f"' _ {}
python3 - "$DEST" <<'EOF'
import json,hashlib,sys,os
d=sys.argv[1]; m=json.load(open(d+"/checkpoint_manifest.json")); bad=0
for f in m["files"]:
    p=os.path.join(d,f["path"])
    if os.path.getsize(p)!=f["size"]: bad+=1; print("SIZE MISMATCH",f["path"])
print("files",len(m["files"]),"bad",bad,"sha",m.get("checkpoint_sha256"))
EOF
