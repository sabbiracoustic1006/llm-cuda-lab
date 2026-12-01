#!/bin/sh
# Full LoRA run, then the QLoRA run (4-bit base).
python lora_train.py lora
python lora_train.py qlora
