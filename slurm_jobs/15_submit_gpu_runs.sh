#!/bin/bash
# Submit the pre-registered A-1..A-4 runs. Run on the cluster login node FROM THIS DIRECTORY:
#   cd "slurm_jobs" && bash 15_submit_gpu_runs.sh
# Required (about 1 GPU-hour for A-1/A-3/A-4, about 2-3 GPU-hours for A-2 on the primary model):
sbatch 11_a1_table_crosscheck.sh
sbatch 13_a3_bigoffset.sh
sbatch 14_a4_teacher_forced.sh
sbatch 12_a2_power_qwen7b.sh
# Optional secondary A-2 models (about 2-3 GPU-hours each). Uncomment to submit:
# sbatch 12b_a2_power_qwen3b.sh
# sbatch 12c_a2_power_internvl2.sh
squeue -u $USER
