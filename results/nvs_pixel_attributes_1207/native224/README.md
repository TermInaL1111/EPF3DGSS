# Equal-budget 224 Gaussian head

This stage uses the candidate selected from the native 504 validation results. The 224 and 504 original and pixel-attribute heads use the same initial checkpoint and training-window order. Each head trains for 12,000 updates under the losses recorded in its configuration. The frozen geometry, scale, source calibration, and query identities are shared. Both resolutions report real-event and all-zero event outcomes separately.

Replay the server score audit from the repository root.

```bash
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
runs=/data/userwj/epf-runs/nvs_head_224_1207
python scripts/audit_nvs_holdout_rasters.py "$runs" "$runs" control pixel --in-place
```

The audit hashes the arrays and scores the original float rasters for 21 DSEC short windows, 463 EventScape short windows, and 12 Thun wide queries per head. Each array contains the target image and both renderings. Training and holdout entry point `scripts/run_nvs_head_224.py`. The native 504 scores are in the sibling `final` and `thun_holdout` directories.
