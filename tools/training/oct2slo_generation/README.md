# oct2slo_generation

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train_oct2slo.sh
sbatch scripts/slurm_train_slo2oct.sh
python probe/eval.py --help
```
