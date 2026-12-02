#!/bin/bash -l
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time 96:00:00
#SBATCH --mem=50G
#SBATCH --ntasks=30
module load singularity
singularity exec docker_image.sif python communication/main.py --comp deigo --arg_name entropy_all_curiosity_only_top_save_agents --alpha None --normal_alpha 0.05 --target_entropy -1.5 --curiosity hidden_state --hidden_state_eta_vision 0.03 --hidden_state_eta_touch 0.5 --hidden_state_eta_prop 0.5 --hidden_state_eta_feedback_voice 0.1 --watch False --be_near False --push_forward False --push_left False --push_right False --save_agents True  --agents $agents_per_job --previous_agents $previous_agents
