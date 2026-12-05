#!/bin/bash
# Placement episodes, one (seed, condition) per array task
# (src/evaluation/placement.py).  Episode j runs seed j / N_CONDITIONS (from
# SEED_FILE, or N_SEEDS consecutive seeds from SEED0) under condition
# j % N_CONDITIONS.  Array task i runs episodes i * EPISODES_PER_TASK onward, so
# the array size is ceil(seeds x conditions / EPISODES_PER_TASK); packing several
# episodes per task keeps the job count under the per-user submit limit.
# Submit from the repo root; a task whose output exists is skipped, so
# resubmitting (or a preemption requeue) only fills in the rest.
#
# The trials in the README's "Placement trials" (EPISODES_PER_TASK=4; the array
# covers ceil(seeds x conditions / 4) tasks).  CONDITIONS defaults to the 13
# conditions of the main comparison.
# Main comparison, 30 seeds (95000-95029) x 13 conditions per task (TASK is near
# or far, see src/experiment.py TASKS):
#   EPISODES_PER_TASK=4 TASK=near OUT=data/runs/placement/main/near sbatch -a 0-97 scripts/cluster/placement.sbatch
#   EPISODES_PER_TASK=4 TASK=far OUT=data/runs/placement/main/far sbatch -a 0-97 scripts/cluster/placement.sbatch
# Low friction (far task, 30 seeds with true mu <= 0.3, from scripts/select_seeds.py; 13 conditions):
#   EPISODES_PER_TASK=4 SEED_FILE=data/runs/placement/low_mu/seeds.txt TASK=far OUT=data/runs/placement/low_mu/far sbatch -a 0-97 scripts/cluster/placement.sbatch
# High friction (30 seeds with true mu >= 0.6; the eta sources only):
#   EPISODES_PER_TASK=4 SEED_FILE=data/runs/placement/high_mu/seeds.txt TASK=far CONDITIONS="true_eta none nominal_eta farthest_eta" OUT=data/runs/placement/high_mu/far sbatch -a 0-29 scripts/cluster/placement.sbatch
# Confirmatory one-probe test (far task, 90 new seeds from 98000, 3 conditions):
#   EPISODES_PER_TASK=4 SEED0=98000 N_SEEDS=90 TASK=far CONDITIONS="none learned:1 random:1" OUT=data/runs/placement/confirm_one_probe/far sbatch -a 0-67 scripts/cluster/placement.sbatch
# A quick check (3 seeds x 3 conditions, to data/work/placement):
#   N_SEEDS=3 CONDITIONS="true_eta none learned:1" sbatch -a 0-8 scripts/cluster/placement.sbatch
#
# Episodes run at the tightest tolerance of interest (0.5 cm, 5 deg) with a
# 20-push cap; looser tolerances and smaller budgets are scored afterwards.
#SBATCH -J placement
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%A_%a.log

set -euo pipefail
OUT=${OUT:-data/work/placement}
MODEL=${MODEL:-data/models/ppo_policy.zip}
SEED0=${SEED0:-95000}
TASK=${TASK:-near}
IMAGE=${IMAGE:-$HOME/uv-py314.sif}
CONDITIONS=${CONDITIONS:-"true_eta none nominal_eta farthest_eta learned:1 random:1 long_fast:1 learned:2 random:2 long_fast:2 learned:3 random:3 long_fast:3"}

read -r -a LIST <<<"$CONDITIONS"
N=${#LIST[@]}
if [ -n "${SEED_FILE:-}" ]; then
    mapfile -t SEEDS <"$SEED_FILE"
else
    mapfile -t SEEDS < <(seq "$SEED0" $((SEED0 + ${N_SEEDS:-30} - 1)))
fi
TOTAL=$((${#SEEDS[@]} * N))
PER_TASK=${EPISODES_PER_TASK:-1}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs "$OUT"
module load apptainer
for ((k = 0; k < PER_TASK; k++)); do
    I=$((SLURM_ARRAY_TASK_ID * PER_TASK + k))
    if ((I >= TOTAL)); then
        break
    fi
    SEED=${SEEDS[$((I / N))]}
    CONDITION=${LIST[$((I % N))]}
    REPORT="$OUT/${SEED}_${CONDITION/:/_}.json"
    if [ -e "$REPORT" ]; then
        echo "$REPORT exists; skipping"
        continue
    fi
    echo "episode $I: $TASK seed $SEED, $CONDITION on $(hostname), commit $(git rev-parse --short HEAD)"
    apptainer exec "$IMAGE" uv run --no-sync python main.py placement-eval \
        --seed "$SEED" --condition "$CONDITION" --task "$TASK" --model "$MODEL" --workers 15 \
        --out "$REPORT.partial"
    mv "$REPORT.partial" "$REPORT"
done
