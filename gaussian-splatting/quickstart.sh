#!/usr/bin/env bash
set -euo pipefail

# Requires a CUDA-capable environment and 30-50 photographs in ./photos/.
# Nerfstudio installation details can vary by OS/CUDA version.

python -m pip install nerfstudio

mkdir -p data

ns-process-data images \
  --data ./photos/ \
  --output-dir ./data/my_object

ns-train splatfacto \
  --data ./data/my_object

# After training, use the config path printed by Nerfstudio:
#
# ns-render camera-path \
#   --load-config outputs/.../config.yml \
#   --camera-path-filename camera_path.json \
#   --output-path output.mp4
