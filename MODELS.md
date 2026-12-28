# Third-party models

`checkpoints/download_models.sh` fetches the models below. `--models minimal` fetches the backbones and embedders; `--models agents` fetches the open-weight models served with vLLM; `--models all` fetches both. RETFound and MedGemma require accepting the terms on their Hugging Face pages, and Llama 4 Scout requires Meta's license approval, before the script can download them.

## Backbones and embedders

| Model | Source | License | Path |
|---|---|---|---|
| RETFound MAE, color fundus | Hugging Face `YukunZhou/RETFound_mae_natureCFP` | CC BY-NC 4.0 | `${EYEAI_ROOT}/upstream/RETFound/weights/RETFound_mae_natureCFP/RETFound_mae_natureCFP.pth` |
| RETFound MAE, OCT | Hugging Face `YukunZhou/RETFound_mae_natureOCT` | CC BY-NC 4.0 | `${EYEAI_ROOT}/upstream/RETFound/weights/RETFound_mae_natureOCT/RETFound_mae_natureOCT.pth` |
| RetSAM | GitHub `Wzhjerry/RetSAM`, checkpoint `retsam_v1_for_public.ckpt` | PolyForm Noncommercial 1.0.0 | `${EYEAI_ROOT}/upstream/RetSAM/ckpt/retsam_v1_for_public.ckpt` |
| XOCT, OCT to OCTA | GitHub `uci-cbcl/XOCT`, `checkpoints_6M/xoct_gn_6M/latest_net_G.pth` | see upstream | `${EYEAI_ROOT}/upstream/XOCT/ckpts/checkpoints_6M/xoct_gn_6M/latest_net_G.pth` |
| ResNet-50 ImageNet-1K V2 | torchvision `ResNet50_Weights.IMAGENET1K_V2`, fetched automatically | BSD | torch hub cache |
| LLaVA-Med v1.5 Mistral-7B | Hugging Face `microsoft/llava-med-v1.5-mistral-7b` | Microsoft Research License | `${EYEAI_DATA}/hf_models/llava-med-v1.5-mistral-7b` |
| PubMedBERT sentence embedder | Hugging Face `NeuML/pubmedbert-base-embeddings` | Apache-2.0 | Hugging Face cache (`HF_HOME`) |
| all-MiniLM-L6-v2 | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | Hugging Face cache |

## Models served with vLLM

Download into `${EYEAI_DATA}/hf_models/<directory>` and serve with `python agent/serve_model.py <name> --jobid <slurm-job-id> --run`.

| Directory | Hugging Face id |
|---|---|
| `gemma-4-31B-it` | `google/gemma-4-31B-it` |
| `medgemma-27b-it` | `google/medgemma-27b-it` |
| `Qwen3.5-122B-A10B-FP8` | `Qwen/Qwen3.5-122B-A10B-FP8` |
| `GLM-4.6V` | `zai-org/GLM-4.6V` |
| `Llama-4-Scout-17B-16E-Instruct` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` |
| `InternVL3_5-38B` | `OpenGVLab/InternVL3_5-38B` |
| `Qwen3-14B` | `Qwen/Qwen3-14B` |

Azure OpenAI models need an Azure resource and `.secrets/azure.env`.
