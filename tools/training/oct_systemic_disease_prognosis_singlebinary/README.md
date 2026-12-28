# oct_systemic_disease_prognosis_singlebinary

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train_copd.sh
sbatch scripts/slurm_train_dementia.sh
sbatch scripts/slurm_train_esrd.sh
sbatch scripts/slurm_train_mi.sh
sbatch scripts/slurm_train_parkinsonism.sh
sbatch scripts/slurm_train_stroke.sh
sbatch scripts/slurm_eval.sh
```
