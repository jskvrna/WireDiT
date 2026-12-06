#!/bin/bash
#SBATCH --job-name=s23dr_eval
#SBATCH --output=s23dr_eval_%j.out
#SBATCH --error=s23dr_eval_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# EVAL_RUNS validation runs of `script.py --sanity`, run i with --seed BASE_SEED + i - 1 (the per-sample
# seed of the diffusion draws); EXTRA_ARGS goes to every run, e.g.
#   EVAL_RUNS=3 EXTRA_ARGS="--sanity_n 50" sbatch -p <gpu partition> eval.slurm
# Submit from the repository root after `uv sync`. `uv` must be on PATH inside the job; add the module
# loads and the partition your cluster needs here or on the sbatch command line.

set -euo pipefail

EVAL_RUNS="${EVAL_RUNS:-5}"
BASE_SEED="${BASE_SEED:-${SLURM_JOB_ID:-12345}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

echo "Starting ${EVAL_RUNS} evaluation run(s) on validation split..."
echo "Base seed: ${BASE_SEED}"
echo "Extra args: ${EXTRA_ARGS:-<none>}"

for run_idx in $(seq 1 "${EVAL_RUNS}"); do
    seed=$((BASE_SEED + run_idx - 1))
    echo "===== Evaluation run ${run_idx}/${EVAL_RUNS} seed=${seed} ====="
    uv run --frozen python script.py --sanity --seed "${seed}" ${EXTRA_ARGS}
done

echo "All evaluation runs completed."
