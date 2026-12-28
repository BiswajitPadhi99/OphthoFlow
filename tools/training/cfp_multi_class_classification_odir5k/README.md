# cfp_multi_class_classification_odir5k

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
sbatch scripts/slurm_train.sh
python probe/eval.py --run_dir <run-dir>
```
