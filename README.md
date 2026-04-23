# DResCA-ECG
Deep Residual Network with Channel Attention for ECG Arrhythmia Classification

This repository contains the official implementation for ECG arrhythmia classification on the MIT-BIH Arrhythmia Database.

## Overview

The proposed DResCA model integrates a deep residual architecture with a lightweight channel attention mechanism for robust beat-level classification. The provided evaluation script reproduces the reported confusion matrix, ROC curves, and training metrics from the paper.

## Requirements

- Python 3.7+
- TensorFlow &gt;= 1.15
- Keras
- NumPy
- SciPy
- scikit-learn
- h5py
- matplotlib
- seaborn

Install dependencies via pip:

```bash
pip install tensorflow==1.15 keras numpy scipy scikit-learn h5py matplotlib seaborn

## File Preparation
### 1. Code Files
This repository includes the following core scripts:
config.py — Hyperparameters and paths
graph.py — Model architecture (DResCA)
utils.py — Data I/O and evaluation metrics
evaluate.py — Standalone evaluation script

### 2. Model Weights
Place the pre-trained weight file MLII-final.hdf5 into the models/ directory:
DResCA-ECG/
├── models/
│   └── MLII-final.hdf5
### 3. Preprocessed Dataset
Due to GitHub file size constraints, the preprocessed HDF5 files are provided via GitHub Release.
Download processed_data.zip from the latest release.
Extract it to the project root directory. The following folder structure will be created automatically:
DResCA-ECG/
└── dataset/
    └── processed/
        ├── train.hdf5
        ├── trainlabel.hdf5
        ├── test.hdf5
        └── testlabel.hdf5
DResCA-ECG/
├── config.py
├── graph.py
├── utils.py
├── evaluate.py
├── models/
│   └── MLII-final.hdf5
└── dataset/
    └── processed/
        ├── train.hdf5
        ├── trainlabel.hdf5
        ├── test.hdf5
        └── testlabel.hdf5
## Quick Start

Run the evaluation script:

```bash
python evaluate.py

This will generate:
results/grad_cam/confusion_matrix_heatmap.png
results/grad_cam/roc_curves.png
