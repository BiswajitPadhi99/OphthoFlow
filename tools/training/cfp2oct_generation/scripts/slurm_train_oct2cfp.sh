#!/bin/bash
#SBATCH --job-name=oct2cfp_p2p
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

PROJ=${EYEAI_ROOT}/tools/training/cfp2oct_generation
REPO=${EYEAI_ROOT}/upstream/pytorch-CycleGAN-and-pix2pix
AB=${EYEAI_DATA}/scratch/ukbiobank/CFP_OCT/AB_combined

cd "$PROJ"
set +u
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow
set -u

if [ ! -d "$AB/train" ]; then
    echo "ERROR: combined-AB dataset not found at $AB/train"
    echo "Run: python scripts/build_combined_ab.py"
    exit 1
fi

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES direction=BtoA run_tag=oct2cfp_p2p_v1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$REPO"
python train.py \
    --dataroot "$AB" \
    --name oct2cfp_p2p_v1 \
    --model pix2pix \
    --direction BtoA \
    --input_nc 3 --output_nc 3 \
    --load_size 256 --crop_size 256 --preprocess scale_width \
    --norm batch --gan_mode vanilla \
    --no_flip \
    --batch_size 32 \
    --n_epochs 50 --n_epochs_decay 50 \
    --lr 2e-4 --lambda_L1 100 \
    --save_epoch_freq 10 --save_latest_freq 5000 \
    --print_freq 200 --num_threads 8 \
    --checkpoints_dir "$PROJ/outputs"

echo "=== job end $(date -Is) ==="
