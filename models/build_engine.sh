#!/usr/bin/env bash
# Build a TensorRT engine from a LiteAnyStereoV2 ONNX model (export_onnx.sh) with trtexec.
#
# usage: build_engine.sh <model.onnx> [--output FILE] [-- extra trtexec args]
#   --output  engine file (default: <this directory>/engines/<onnx name>_fp16.engine)
# The engine depends on the GPU and the TensorRT version: build it on the machine that runs it.
set -euo pipefail

usage() { sed -n '2,6p' "$0"; }
[[ $# -ge 1 ]] || { usage; exit 1; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }

onnx="$1"; shift
output=""; extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) output="$2"; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) echo "unknown option: $1" >&2; usage; exit 1 ;;
  esac
done
[[ -f "$onnx" ]] || { echo "ONNX not found: $onnx" >&2; exit 1; }
if [[ -z "$output" ]]; then
  output="$(cd "$(dirname "$0")" && pwd)/engines/$(basename "$onnx" .onnx)_fp16.engine"
fi
mkdir -p "$(dirname "$output")"

TRTEXEC="${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}"
[[ -x "$TRTEXEC" ]] || { echo "trtexec not found (install libnvinfer-bin or set TRTEXEC=...)" >&2; exit 1; }

# The exported ONNX has a fixed input shape, so no shape options are needed.
echo "Building ${output}"
echo "  from ${onnx} (FP16). This takes a few minutes..."
"$TRTEXEC" --onnx="$onnx" --saveEngine="$output" --fp16 --skipInference "${extra[@]}"
echo "Done: ${output}"
