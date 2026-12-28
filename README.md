# OphthoFlow

## Install

1. Set three environment variables: `EYEAI_ROOT` (this checkout; defaults to the checkout when unset), `EYEAI_ENVS` (the directory for the conda environments) and `EYEAI_DATA` (the directory for datasets, downloaded models and caches).
2. Create the environments. For each `<name>` in `ophthoflow` and `ophthoflow-llava`:

   ```bash
   conda env create -p "$EYEAI_ENVS/<name>" -f envs/<name>.yml
   "$EYEAI_ENVS/<name>/bin/pip" install -r envs/<name>.requirements.txt
   ```

   `ophthoflow-llava` is needed only for the LLaVA-Med baseline. Open-weight models are served with vLLM 0.23.
3. Clone the upstream repositories at their pinned commits and apply the patches: `bash upstream/setup.sh`.
4. If you use an Azure OpenAI model, copy `.secrets/azure.env.example` to `.secrets/azure.env` and fill it in.

## Download

```bash
bash checkpoints/download_weights.sh                   # trained tool weights and the retrieval store
bash checkpoints/download_models.sh --models minimal   # third-party backbones and embedders
bash checkpoints/download_models.sh --models agents    # open-weight models served with vLLM
```

`MODELS.md` lists every third-party model, its source, license and target path. Some repositories need a one-time access request on Hugging Face before the script can fetch them.

Benchmark:

```bash
hf download BiswajitPadhi99/ophthobench --repo-type dataset --local-dir benchmark
python benchmark/resolve_images.py --base benchmark --roots roots.yaml --out benchmark/resolved
```

`roots.yaml` maps each dataset to your local copy; the names are the values of the `dataset` column in `benchmark/images/manifest.csv`:

```yaml
datasets:
  ACRIMA: /path/to/ACRIMA
  chaksu: /path/to/chaksu
  chest_xray: benchmark/adversarial/images/chest_xray
  natural: benchmark/adversarial/images/natural
```

Pass the resolved item files to the evaluation scripts with `--items`.

## Run

```bash
bash agent/backend/start_backends_local.sh     # tool and retrieval backends, on a GPU node
python agent/cli.py --model gpt-5.3            # terminal
bash agent/ui/launch_ui.sh                     # web UI
```

Tools without the agent:

```bash
python tools/inference/run_inference.py --modality {cfp,oct,slo,rnflt} --image <path> --out result.json [--device cuda --amp]
```

Open-weight models: `python agent/serve_model.py <name> --jobid <slurm-job-id> --run`. Model settings are in `agent/configs/config.yaml`; per-experiment variants are `agent/configs/config_<name>.yaml`, selected with `EYEAI_CONFIG`.

## Evaluate

| Level | Commands |
|---|---|
| 1, tools | `python tools/inference/run_eval.py`; per tool, `python tools/training/<tool>/probe/eval.py` |
| 2, VQA | `evaluation/qa/evaluation/run_agent_eval.py`, `direct_eval.py`, `oracle/run_oracle.py`; then `normalizer/run_normalizer.py`, `normalizer/apply_normalized.py`, `results/run_all.py` |
| 3, workflow | `EYEAI_CONFIG=agent/configs/config_orch_<name>.yaml python evaluation/orchestration/run_orchestration_eval.py` (`run_orchestration_eval_textparsed.py` for text-protocol backbones), then `score_orchestration.py` |
| Adversarial set | `evaluation/qa/evaluation/safety_probing/`: the runners, then `run_j2.py` and `scoring/score_probes.py` |
| Ablation | `evaluation/qa/evaluation/ablation/run_ablation.py`, then `summarize_ablation.py` |
| Fairness | `evaluation/qa/evaluation/fairness/map_fairness.py`, `fairness_stats.py`, `fairness_results.py` |

## Cluster settings

SLURM scripts read `${SLURM_ACCOUNT}`, `${SLURM_PARTITION_2GPU}` and `${SLURM_PARTITION_4GPU}`. `#SBATCH` lines do not expand variables, so pass `--account` and `--partition` on the `sbatch` command line. Export `EYEAI_ROOT` before `sbatch`. Scripts that reach vLLM servers on other nodes append `NODE_DOMAIN` to the node name when it is set. Training configs point to datasets through `${EYEAI_DATA}`; set these paths to your copies of the datasets.
