#!/usr/bin/env bash
# huggingface.co was not reachable when this was built; Docker Hub serves the same safetensors as an OCI artifact.
set -euo pipefail
dest="${1:-${QWEN3_PATH:-$HOME/models/qwen3-0.6b}}"
mkdir -p "$dest" && cd "$dest"
tok=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:ai/qwen3:pull" \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['token'])")
curl -s -H "Authorization: Bearer $tok" -H "Accept: */*" \
  https://registry-1.docker.io/v2/ai/qwen3/manifests/0.6b-safetensors > manifest.json
python3 - "$tok" <<'PY'
import json, subprocess, sys
tok = sys.argv[1]
for layer in json.load(open("manifest.json"))["layers"]:
    name = layer["annotations"]["org.cncf.model.filepath"]
    subprocess.run(["curl", "-sL", "-o", name, "-H", f"Authorization: Bearer {tok}",
                    f"https://registry-1.docker.io/v2/ai/qwen3/blobs/{layer['digest']}"], check=True)
    print(name, layer["size"])
PY
