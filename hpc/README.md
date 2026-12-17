# MERT on Kuma

This job resumes the layer-12 MERT extraction from the per-track CSV files in
`data/mert_parts/`. The final output is `data/features/mert_features.csv`.

1. Connect to `kuma.hpc.epfl.ch` with your Gaspar account (use EPFL VPN if off
   campus). Work in a personal directory such as
   `/work/cs-433/<username>/ML_projet_2`.
2. Copy these paths from the local project, preserving their layout:
   `data/audio_pcm/`, `data/mert_parts/`, `extraction/feature_mert.py`,
   `extraction/extract_mert.py`, `.cache/huggingface/`, and `hpc/`.
   The original videos are not needed. Copying `data/mert_parts/` while the local
   CPU job is still running gives Kuma a snapshot; it may recompute any tracks
   completed locally after that snapshot.
3. On Kuma, in the copied project directory, create a Linux Python environment:

   ```bash
   module load gcc python py-virtualenv
   virtualenv --system-site-packages .venv-linux
   source .venv-linux/bin/activate
   python -m pip install --no-cache-dir -r hpc/requirements-mert.txt
   ```

   Install a CUDA-enabled PyTorch build using the command selected for the
   cluster on <https://pytorch.org/get-started/locally/>. Do not copy the
   Windows `.venv` directory.
4. Submit from the project directory:

   ```bash
   sbatch hpc/kuma_mert.sbatch
   ```

   If your Gaspar login has multiple Slurm accounts, add
   `--account=<your-account>` to `sbatch`.
5. Monitor with `squeue -u "$USER"` and `tail -f mert-<job-id>.out`. When the job
   completes, copy `data/features/mert_features.csv` back to the local project.

The job requests one L40S GPU with Kuma's academic QoS. Check
[SCITAS Kuma](https://scitas-doc.epfl.ch/supercomputers/kuma/) and
[data transfer](https://scitas-doc.epfl.ch/user-guide/data-management/transferring-data/)
for connection and transfer details.
