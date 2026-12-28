# cfp_quality_assessment

In the `ophthoflow` environment, with the dataset paths in `configs/` set to your copies of the data:

```bash
python probe/train.py --config configs/config_cls.yaml
sbatch slurm/eval.sbatch
```
