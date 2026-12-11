#!/bin/bash
#SBATCH --job-name=aerocore-c-f1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/aerocore_%j.out

# Portable Linux HPC / SLURM build & execution script for AeroCore-C
# Demonstrates F1 cluster drop-in compatibility with zero Python / zero Docker.

set -euo pipefail

mkdir -p build logs
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build --parallel "$(nproc)"
ctest --test-dir build --output-on-failure

./build/aerocore pipeline --config configs/default.ini --split scarce --epochs 80
