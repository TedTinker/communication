#!/bin/bash -l
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time 96:00:00
#SBATCH --mem=50G
#SBATCH --ntasks=30
module load singularity
singularity exec docker_image.sif python communication/main.py --comp deigo --arg_name entropy_no_top_then_all_save_agents --alpha None --normal_alpha 0.05 --target_entropy -1.5 --touch_top False --epochs 60000 --switch_epoch 30000 --tasks_after_switch 1,2,3,4,5,6 --save_agents True  --agents $agents_per_job --previous_agents $previous_agents
