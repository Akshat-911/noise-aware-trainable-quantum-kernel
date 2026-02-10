# Noise-Aware Trainable Quantum Kernel Learning

This project implements a hybrid quantum–classical kernel learning framework
using parameterized quantum feature maps and classical SVMs.

## Key Features
- Trainable quantum kernels
- Classical optimization of quantum embeddings
- Noise-aware simulation using depolarizing and readout noise
- Benchmarking against classical and fixed quantum kernels

## Run
pip install -r requirements.txt
python main.py

## Results
The trainable quantum kernel improves classification accuracy over fixed
quantum kernels and remains robust under realistic noise models.
