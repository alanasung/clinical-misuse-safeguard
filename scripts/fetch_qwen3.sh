#!/usr/bin/env bash
# Pulls the Qwen3 safetensors that Docker publishes as an OCI artifact, through Google's public mirror,
# because Docker Hub rate-limits anonymous pulls. Usage: fetch_qwen3.sh <dest> [0.6b|1.7b]
set -euo pipefail
dest="${1:-${QWEN3_PATH:-$HOME/models/qwen3-0.6b}}"
base=https://mirror.gcr.io/v2/ai/qwen3
mkdir -p "$dest" && cd "$dest"
curl -sfL -H "Accept: */*" "$base/manifests/${2:-0.6b}-safetensors" -o manifest.json
python3 - "$base" <<'PY'
import hashlib, json, subprocess, sys
base = sys.argv[1]
for layer in json.load(open("manifest.json"))["layers"]:
    name = layer["annotations"]["org.cncf.model.filepath"]
    subprocess.run(["curl", "-sfL", "-o", name, f"{base}/blobs/{layer['digest']}"], check=True)
    with open(name, "rb") as f:
        if "sha256:" + hashlib.file_digest(f, "sha256").hexdigest() != layer["digest"]:
            sys.exit(f"checksum mismatch: {name}")
    print(name, layer["size"])
PY
