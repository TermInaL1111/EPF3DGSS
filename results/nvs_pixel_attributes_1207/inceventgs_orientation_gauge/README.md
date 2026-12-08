# Camera-axis alignment sensitivity on common future queries

A center-only Sim(3) leaves rotation around near-linear source tracks weakly constrained. This comparison uses the same map twice, with independently computed query transformations. The rotation for the second transform comes from the camera axes of the observed fitting prefix. A positive scale and translation then fit the same source centers. The source orientations enter the evaluation transform. The scene weight and model inputs follow the registered event-only setup.

Zurich validation uses the two gauge variants for EPF. The three strict holdout clips use both variants for EPF and IncEventGS. Every EPF zero-event arm shares the query transformation of its real-event arm. Both gauges keep the query identity, reference camera, target raster, and cutoff fixed. Individual reports contain the array paths and SHA-256 values.

Replay and audit from the repository root on the server.

```bash
bash scripts/run_pixel_inceventgs_pair.sh 0 default validation-gauge-224
bash scripts/run_pixel_inceventgs_pair.sh 1 default validation-gauge-504
bash scripts/run_pixel_inceventgs_pair.sh 0 default strict-gauge-224
bash scripts/run_pixel_inceventgs_pair.sh 1 default strict-gauge-504
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python scripts/audit_inceventgs_orientation_gauge.py
python scripts/audit_inceventgs_orientation_gauge.py --holdout
```
