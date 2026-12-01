#!/bin/sh
# DPO run, then the speed test of the kernels.
N_TRAIN_PREFIX=1500 python dpo_train.py
python bench_kernels.py
