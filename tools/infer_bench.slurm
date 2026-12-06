#!/bin/bash
#SBATCH --job-name=s23dr-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=s23dr-bench-%j.out
# Run tools/infer_bench.py subcommands in sequence inside one job. Submit from the repository root after
# `uv sync` (`uv` must be on PATH inside the job; add your cluster's module loads here if it needs any):
#   sbatch -p <partition> [--gres=none] [--time=..] tools/infer_bench.slurm '<args>' ['<args>' ...]
# Each quoted argument is one `infer_bench.py <args>` invocation (eval'd, so $WORK expands inside the job);
# an argument starting with '!' is instead eval'd verbatim as a shell command (e.g. a py-spy-wrapped call).
# $WORK is a job-local scratch dir on the node (test-server style data layout + HF datasets cache), removed at exit.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
WORK=/tmp/s23dr_bench_${SLURM_JOB_ID}
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
echo "[job] id=$SLURM_JOB_ID node=$(hostname) partition=$SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK work=$WORK"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv; fi
LC_ALL=C lscpu | grep -E '^(Model name|CPU\(s\)|Socket|Thread)'
df -hT /tmp | tail -1
for cmd in "$@"; do
    echo "[job] >>> $cmd"
    t0=$(date +%s.%N)
    if [[ $cmd == '!'* ]]; then eval "${cmd#!}"; else eval "uv run --frozen python tools/infer_bench.py $cmd"; fi
    echo "[job] <<< $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b - a}') s wall (incl. uv + interpreter start)"
done
