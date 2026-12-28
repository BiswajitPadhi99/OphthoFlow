# modality_detection

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train_v2.sh
python probe/eval.py --run_dir <run-dir>
```
