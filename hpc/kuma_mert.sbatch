#!/bin/bash -l
#SBATCH --job-name=mert95m
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=mert-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"
module load gcc python py-virtualenv
source .venv-linux/bin/activate

export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

python - <<'PY'
import torch
print(f"PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}", flush=True)
if not torch.cuda.is_available():
    raise SystemExit("The job has no CUDA-enabled PyTorch/GPU; stopping before extraction")
print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
PY

python -u -m extraction.extract_mert --audio-dir data/audio_pcm
