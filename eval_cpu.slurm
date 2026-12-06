#!/bin/bash
#SBATCH --job-name=s23dr_eval_cpu
#SBATCH --output=s23dr_eval_cpu_%j.out
#SBATCH --error=s23dr_eval_cpu_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# CPU version of eval.slurm: EVAL_RUNS runs of `script.py --sanity --device cpu`, run i with
# --seed BASE_SEED + i - 1; EXTRA_ARGS goes to every run, e.g.
#   EXTRA_ARGS="--sanity_n 10" sbatch -p <cpu partition> eval_cpu.slurm
# Submit from the repository root after `uv sync`. `uv` must be on PATH inside the job; add the module
# loads and the partition your cluster needs here or on the sbatch command line.
# Thread counts need no exports: the model process uses all CPUs of the job (torch's default) and
# script.py limits its preprocessing workers to one thread each.

set -euo pipefail

EVAL_RUNS="${EVAL_RUNS:-1}"
BASE_SEED="${BASE_SEED:-${SLURM_JOB_ID:-12345}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

echo "Starting ${EVAL_RUNS} CPU evaluation run(s) on validation split..."
echo "Base seed: ${BASE_SEED}"
echo "Extra args: ${EXTRA_ARGS:-<none>}"

for run_idx in $(seq 1 "${EVAL_RUNS}"); do
    seed=$((BASE_SEED + run_idx - 1))
    echo "===== CPU evaluation run ${run_idx}/${EVAL_RUNS} seed=${seed} ====="
    uv run --frozen python script.py --sanity --device cpu --seed "${seed}" ${EXTRA_ARGS}
done

echo "All CPU evaluation runs completed."
