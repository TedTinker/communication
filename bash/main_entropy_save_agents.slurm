#!/bin/bash -l
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time 96:00:00
#SBATCH --mem=50G
#SBATCH --ntasks=30
module load singularity
singularity exec docker_image.sif python communication/main.py --comp deigo --arg_name entropy_save_agents --alpha None --normal_alpha 0.05 --target_entropy -1.5 --save_agents True  --agents $agents_per_job --previous_agents $previous_agents
