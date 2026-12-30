#!/bin/bash
#SBATCH --job-name=exa-beam
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=64
#SBATCH --output=log-%j.txt
#SBATCH --error=errors-%j.txt

source $HOME/python-env/bin/activate

nvidia-smi
srun python3 exa_beam.py

deactivate