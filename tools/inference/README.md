# tools/inference

Download the weights first with `bash checkpoints/download_weights.sh`. Then, in the `ophthoflow` environment:

```bash
python run_inference.py --modality {cfp,oct,slo,rnflt} --image <path> [--out <json>] [--device <dev>] [--amp]
python run_eval.py
```
