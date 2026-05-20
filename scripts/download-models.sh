#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

download_if_missing() {
  local url="$1"
  local output="$2"
  if [[ -s "${output}" ]]; then
    echo "exists: ${output}"
    return
  fi
  echo "downloading: ${output}"
  curl -L --fail --retry 3 --connect-timeout 20 -o "${output}.part" "${url}"
  mv "${output}.part" "${output}"
}

download_if_missing \
  "https://huggingface.co/ApacheOne/insightface/resolve/main/insightface/models/buffalo_l/w600k_r50.onnx" \
  "${MODELS_DIR}/w600k_r50.onnx"

download_if_missing \
  "https://github.com/facenox/face-antispoof-onnx/releases/download/v1.0.0/best_model.onnx" \
  "${MODELS_DIR}/liveness_facenox.onnx"

echo "models ready"
