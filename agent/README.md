# agent

```bash
bash backend/start_backends_local.sh      # or: sbatch backend/deploy_backends.sh
python cli.py --model <name>              # terminal
bash ui/launch_ui.sh                      # web UI
python serve_model.py <name> --jobid <slurm-job-id> --run    # serve an open-weight model
```

Settings are in `configs/config.yaml`; select a variant with `EYEAI_CONFIG=configs/config_<name>.yaml`. Tests: `for f in tests/test_*.py; do python "$f"; done` in the `ophthoflow` environment with `EYEAI_ROOT` exported.
