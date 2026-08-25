#!/bin/bash
#BSUB -J MHQATT-Baselines_llama            # Job name
#BSUB -gpu "num=1:mode=exclusive_process:gmodel=NVIDIAA100_SXM4_80GB"
#BSUB -P 100
#BSUB -n 1                      # Number of CPU cores
#BSUB -o llama_baseline.out           # Standard output file
#BSUB -e llama_baselines.err           # Standard error file

# Load Miniforge and activate your conda environment
#source $HOME/miniforge/bin/activate
source /opt/share/miniforge3/bin/activate
conda activate mlone

# Run your Python command
python baselines_ccc.py \
    --dataset_name MHQATT-FINQA \
    --model_name llama3_1_8b_it