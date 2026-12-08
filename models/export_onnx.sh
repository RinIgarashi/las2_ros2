#!/usr/bin/env bash
# Create a LiteAnyStereoV2 ONNX model with the official export script.
#
# usage: export_onnx.sh <s|m|l|h> [--height H --width W]
#   s|m|l|h          model size (LAS2-S / M / L / H)
#   --height/--width input resolution of the model, multiples of 32 (default 480 x 864)
# Output: <this directory>/onnx/las2_<size>_<H>x<W>.onnx
#
# Steps (each is skipped when its result already exists):
#   1. LiteAnyStereo source (MIT) at a pinned commit       -> .upstream/LiteAnyStereo
#   2. checkpoint LAS2_<SIZE>.pth (MIT) at a pinned revision -> checkpoints/
#   3. Python environment (uv, requirements.txt)           -> .venv
#   4. export (CPU, about 1 min) and comparison of the ONNX model with PyTorch
set -euo pipefail

UPSTREAM_REPO="https://github.com/TomTomTommi/LiteAnyStereo.git"
UPSTREAM_COMMIT="9976f49e2fd31874fd1d14b68695d74ad178c957"  # pinned for reproducibility
HF_REPO="tomtomtommi/LiteAnyStereoV2"
HF_REVISION="17788d91618646fa781a14462e2926a034b9f49d"      # pinned for reproducibility

usage() { sed -n '2,8p' "$0"; }
[[ $# -ge 1 ]] || { usage; exit 1; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }

size="$1"; shift
[[ "$size" =~ ^[smlh]$ ]] || { echo "model size must be s, m, l or h (got '$size')" >&2; exit 1; }
height=480; width=864
while [[ $# -gt 0 ]]; do
  case "$1" in
    --height) height="$2"; shift 2 ;;
    --width) width="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; usage; exit 1 ;;
  esac
done
if (( height % 32 != 0 || width % 32 != 0 )); then
  echo "height and width must be multiples of 32 (got ${height}x${width})" >&2
  exit 1
fi
command -v uv >/dev/null || {
  echo "uv not found: install it (https://docs.astral.sh/uv/getting-started/installation/)" >&2
  exit 1
}

dir="$(cd "$(dirname "$0")" && pwd)"
src="${dir}/.upstream/LiteAnyStereo"
ckpt="${dir}/checkpoints/LAS2_${size^^}.pth"
venv="${dir}/.venv"
onnx="${dir}/onnx/las2_${size}_${height}x${width}.onnx"

# 1. source
if [[ "$(git -C "$src" rev-parse HEAD 2>/dev/null || true)" != "$UPSTREAM_COMMIT" ]]; then
  echo "[1/4] LiteAnyStereo source (${UPSTREAM_COMMIT:0:8})"
  [[ -d "$src/.git" ]] || git clone -q "$UPSTREAM_REPO" "$src"
  git -C "$src" fetch -q origin "$UPSTREAM_COMMIT"
  git -C "$src" checkout -q --detach "$UPSTREAM_COMMIT"
else
  echo "[1/4] LiteAnyStereo source: up to date"
fi

# 2. checkpoint
if [[ ! -s "$ckpt" ]]; then
  echo "[2/4] Downloading $(basename "$ckpt") from https://huggingface.co/${HF_REPO}"
  mkdir -p "$(dirname "$ckpt")"
  curl -fL -C - --retry 3 -o "${ckpt}.part" \
    "https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}/$(basename "$ckpt")"
  mv "${ckpt}.part" "$ckpt"
else
  echo "[2/4] Checkpoint: $(basename "$ckpt") exists"
fi

# 3. Python environment (rebuilt when requirements.txt changes)
stamp="${venv}/.requirements.txt"
if ! cmp -s "${dir}/requirements.txt" "$stamp"; then
  echo "[3/4] Python environment (${venv})"
  uv venv -q --allow-existing -p 3.10 "$venv"
  VIRTUAL_ENV="$venv" uv pip install -q --index-strategy unsafe-best-match \
    -r "${dir}/requirements.txt"
  cp "${dir}/requirements.txt" "$stamp"
else
  echo "[3/4] Python environment: up to date"
fi

# 4. export + check against PyTorch
echo "[4/4] Exporting LAS2-${size^^} at ${height}x${width} -> ${onnx}"
mkdir -p "$(dirname "$onnx")"
cd "$src"
"${venv}/bin/python" -W ignore export_onnx.py --version las2 --model_size "$size" \
  --restore_ckpt "$ckpt" --height "$height" --width "$width" --output_name "$onnx" --simplify
"${venv}/bin/python" -W ignore verify_onnx.py --version las2 --model_size "$size" \
  --ckpt "$ckpt" --height "$height" --width "$width" --onnx_file "$onnx"
echo "Done: ${onnx}"
