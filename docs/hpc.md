# Training on the NHR@FAU Alex cluster

Recording and real-robot runs happen on the laptop. Training runs on one A100 of the
Alex cluster through Slurm. Datasets reach the cluster through the Hugging Face Hub.

## Layout

| Path | Content |
|---|---|
| `~/projects/lerobot/so101-inspect-sort` | This repository (`git clone`) |
| `$WORK/lerobot/so101-inspect-sort` (`$PROJ_DATA`) | Python environment, caches, datasets, checkpoints, logs |

[`scripts/hpc/env.sh`](../scripts/hpc/env.sh) points every cache (Hugging Face, uv, PyTorch,
XDG) into `$PROJ_DATA` and sets a private `umask`. It changes nothing outside this project:
no `~/.bashrc` edits and no shared caches.

## One-time setup (login node)

```bash
mkdir -p ~/projects/lerobot && cd ~/projects/lerobot
git clone https://github.com/siddhanttilekar/so101-inspect-sort.git
cd so101-inspect-sort
./scripts/hpc/setup_env.sh        # LeRobot 0.7.1 (training + smolvla extras), CUDA 12.6 PyTorch, Python 3.12
./scripts/hpc/prefetch_smolvla.sh  # pretrained SmolVLA and its backbone, for offline fine-tuning
```

## Training

Compute nodes may have no internet access, so download first on the login node, then submit:

```bash
./scripts/hpc/prefetch.sh <user>/<dataset>
./scripts/hpc/submit.sh act <user>/<dataset> act_v1              # 40k steps, batch 8
./scripts/hpc/submit.sh smolvla <user>/<dataset> smolvla_v1      # 20k steps, batch 64
squeue --me                                                       # job state
tail -f $WORK/lerobot/so101-inspect-sort/logs/act-train-<jobid>.out
```

Checkpoints are written to `$PROJ_DATA/outputs/<run>_<jobid>/`.

`prefetch.sh` stores each dataset in `$PROJ_DATA/datasets/<repo_id>` and then loads it once
in offline mode, exactly as a job does. Jobs load from that folder with `--dataset.root`.

### Sharing the account with other projects

Other projects on the same account take precedence. `submit.sh` refuses to submit
while any job not belonging to this project (`act-train`, `smolvla-train`) is waiting in the
queue, and lists those jobs. `FORCE=1` overrides the check. Every job from this project is
also submitted with `--nice=500`, so it queues behind other waiting jobs of the account.

## Notes

- The cluster has no system ffmpeg. Dataset videos are decoded with PyAV, which ships its own.
- Job names are generic (`act-train`), since `squeue` shows them to all users.
- SmolVLA fine-tuning starts from `lerobot/smolvla_base`, which expects three cameras named
  `camera1`..`camera3`. The job maps the dataset's cameras onto them in sorted order and fills
  the remaining slots with empty images (`--rename_map`, `--policy.empty_cameras`).
- Smoke tests of the whole setup on a small public SO-101 dataset:
  `./scripts/hpc/prefetch.sh lerobot/svla_so101_pickplace`, then
  `./scripts/hpc/submit.sh act lerobot/svla_so101_pickplace smoke_act 2000 8 00:30:00` and
  `./scripts/hpc/submit.sh smolvla lerobot/svla_so101_pickplace smoke_vla 300 64 00:30:00`.
