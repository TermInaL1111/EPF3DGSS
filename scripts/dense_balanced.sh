#!/bin/bash
set -euo pipefail
bash scripts/dense_replica_maps.sh "$1" balanced
bash scripts/dense_replica_render.sh "$1" balanced
