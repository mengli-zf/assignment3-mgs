#!/bin/bash
#SBATCH --job-name=mgs_blas1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.out

./compile_seagull.sh
./mgs > output.txt
echo "Done. Wrote output.txt"

