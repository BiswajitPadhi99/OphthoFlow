# oct_multi_disease_classification

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train_balanced.sh
sbatch scripts/slurm_train_posweight.sh
python probe/eval.py --run_dir <run-dir>
```
