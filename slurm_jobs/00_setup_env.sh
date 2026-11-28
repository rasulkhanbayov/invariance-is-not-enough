#!/bin/bash
# Run this ONCE, interactively, on one of the SHARED PHYSICAL SERVERS
# (<shared-server-hostname> or <shared-server-hostname-2>), NOT on <cluster-login-node> -- the login node kills
# stray long-running user processes (python, conda installers included), per
# the the GPU cluster user guide. SSH there first:
#   ssh <username>@<shared-server-hostname>
# then run this script from the same path (home directory is shared/symlinked
# across <cluster-login-node>, the shared servers, and compute nodes, so no copying
# is needed).
#
# Safe to re-run: the conda install step is skipped if already present, and
# the env-create step is skipped if the env already exists.
set -euo pipefail

CONDA_DIR="$HOME/miniconda3"

if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    echo "== conda not found at $CONDA_DIR -- installing Miniconda =="
    TMP_INSTALLER="$HOME/miniconda_installer.sh"
    curl -fsSL -o "$TMP_INSTALLER" \
        https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash "$TMP_INSTALLER" -b -p "$CONDA_DIR"
    rm -f "$TMP_INSTALLER"
    echo "== Miniconda installed to $CONDA_DIR =="
else
    echo "== conda already installed at $CONDA_DIR =="
fi

# Make conda available in THIS shell without requiring a fresh login.
source "$CONDA_DIR/etc/profile.d/conda.sh"

# Newer Anaconda default channels (pkgs/main, pkgs/r) require Terms of
# Service acceptance before any env can be created or solved against them.
# This is a policy change on Anaconda's side, not something specific to this
# script -- accept once, non-interactively, so env creation below does not
# fail with CondaToSNonInteractiveError.
echo "== accepting Anaconda channel Terms of Service (one-time) =="
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

echo "== creating conda env rendequiv (python 3.10) if missing =="
if ! conda env list | grep -q "^rendequiv "; then
    conda create -y -n rendequiv python=3.10
fi

conda activate rendequiv

echo "== installing packages (this takes a few minutes, mostly torch) =="
pip install --upgrade pip
# torch 2.6.0 was never published on the cu121 wheel index (it tops out at
# 2.5.1+cu121); 2.6.0 shipped on cu124 instead. The cu124 wheel bundles its
# own CUDA 12.4 runtime, so it works on the A100/H200 nodes regardless of
# which `module load cuda...` toolkit is active -- the sbatch scripts' own
# `module load cuda12.1/toolkit` line is for OTHER tools that need the
# system toolkit, not for PyTorch itself.
#
# torchvision 0.21.0 is the release built against torch 2.6.0 (InternVL2-8B
# needs torchvision for its image transform pipeline). torch and torchvision
# MUST be installed in the SAME pip command, both pinned, both from the
# cu124 index: a separate later `pip install torchvision` with no pin (as an
# earlier version of this script had) silently upgrades torch itself as a
# side effect of resolving torchvision's own dependency on the latest torch
# -- that is what happened here previously (torch was pulled from 2.6.0 to
# 2.13.0). Do not split this into two pip calls again.
pip install "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.49" accelerate qwen-vl-utils pillow numpy
# InternVL2-8B's modeling code (loaded via trust_remote_code from the HF Hub)
# imports einops and timm directly; neither is a transformers dependency, so
# without them the run fails at model-load time with ImportError, not at
# import time in this script -- found when 04_full_internvl2.sh actually ran.
pip install einops timm

echo
echo "== done. =="
echo "IMPORTANT: run 'conda init bash' once and re-login, OR always source"
echo "  $CONDA_DIR/etc/profile.d/conda.sh"
echo "before 'conda activate rendequiv' in any NEW shell (including inside"
echo "sbatch scripts) -- conda activate does not work in a fresh non-interactive"
echo "shell without sourcing conda.sh first. The sbatch scripts in this"
echo "directory already do this for you."
echo
echo "Verify GPU visibility works from THIS shell (a shared server, may or may"
echo "not have a free GPU right now -- the real check that matters happens"
echo "inside the actual sbatch job on a the GPU cluster compute node):"
echo "  conda activate rendequiv && python3 -c 'import torch; print(torch.cuda.is_available())'"
