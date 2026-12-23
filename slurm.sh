#!/bin/bash
#SBATCH --job-name=exa-beam
#SBATCH --partition=gpu
#SBATCH --output=log-%j.txt
#SBATCH --error=errors-%j.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --mem=256G
#SBATCH --time=02:00:00

source $HOME/python-env/bin/activate

nvidia-smi
srun python3 exa_beam.py

deactivate