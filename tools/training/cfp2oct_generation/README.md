# cfp2oct_generation

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train_cfp2oct.sh
sbatch scripts/slurm_train_oct2cfp.sh
sbatch scripts/slurm_eval.sh
sbatch scripts/slurm_eval_oct2cfp.sh
```
