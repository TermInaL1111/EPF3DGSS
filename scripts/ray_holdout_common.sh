# Frozen raster export shared by validated ray-head studies.
holdout() (
    arm="$1"
    export CUDA_VISIBLE_DEVICES="$2"
    exec 9>"$run/epf-gpu$2.lock"
    flock 9
    train_dir="$work/${arm}_train"
    endpoint=$(python -c 'import json,sys; print("step_%06d.pt" % json.load(open(sys.argv[1]))["steps"])' "$train_dir/config.json")
    weight="$train_dir/$endpoint"
    folder="$work/${arm}_holdout"
    sha256sum --status -c "$work/$arm.inputs.sha256"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["head"])' "$work/${arm}_train/config.json")
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head "$head" --target-offset 4 --image-size "${RAY_IMAGE_SIZE:-504}" --seed 11 --lpips --init-head "$weight" \
        --report-source-depth --steps 0 --save-query-rasters
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weight" "$folder/thun.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --report-coverage --preview "$folder/thun.png" --sequences thun_00_a \
        --save-query-rasters "$folder/rasters_thun"
)
