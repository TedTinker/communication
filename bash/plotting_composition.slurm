#!/bin/bash -l
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time 96:00:00
#SBATCH --mem=50G
module load singularity
singularity exec docker_image.sif python communication/plotting_composition.py --comp deigo --arg_title ___entropy_all_curiosity_no_top_then_all_save_agents+entropy_all_curiosity_no_top_then_top_save_agents+entropy_all_curiosity_only_top_save_agents+entropy_all_curiosity_save_agents___ --arg_name plotting_composition
