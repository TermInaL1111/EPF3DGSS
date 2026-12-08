# Equal-budget 224 and 504 heads on the registered future-query pairs

The 224 files contain the original and pixel-attribute heads. The 504 files and float rasters are in the sibling `inceventgs_pair_holdout` archive and its associated server run. Each JSON records the fit event hash and the hash and path of the original raster array. The summary checks the 224 and 504 checkpoint hashes against their respective validation reports. It also checks target bytes, fit intervals, query intrinsics and poses, and IncEventGS results against the registered baseline. Real and all-zero EPF renderings share the same real-event query transform within each head.

Run the 224 replay and audit from the repository root.

```bash
bash scripts/run_pixel_inceventgs_pair.sh 1 default strict-pair-224
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python scripts/audit_pixel_inceventgs_pair.py --compare-224 /data/userwj/epf-runs/nvs_head_224_1207
```

The 504 replay uses `strict-pair` in place of `strict-pair-224`.
