# RS-Gformer

This repository contains the code for our work **"Robust Secure Beamforming via Graph Transformers under Eavesdropper CSI Uncertainty"**.

The code is provided for research and reproducibility purposes.

## Requirements

The implementation is based on Python 3 and PyTorch.

## Introduction

The repository includes the following components:

- `networks.py`: Neural network architectures.
- `loss_function_PGD_relative_epsilon.py`: Robust training functions.
- `common_function/` and `models/`: Supporting modules.
- `config.yaml`: Experimental configurations.

Data generation, training, and evaluation scripts are provided in the root directory.

## Training and Testing

The main training program is `main_training_robust.py`.

For generalization across different numbers of LU-Eve pairs, use `main_training_for_K_J_pair_generalization.py`.

Dataset generation and plotting scripts are also included.

## Citation

If you find this repository useful for your research, please cite the associated paper when available.