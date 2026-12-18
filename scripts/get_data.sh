#!/bin/sh
# ~188 MB. LFW, mirrored on Hugging Face with identity labels.
set -e
cd "$(dirname "$0")/../data"
[ -f lfw-train.parquet ] || curl -L -o lfw-train.parquet \
  https://huggingface.co/datasets/logasja/lfw/resolve/main/data/train-00000-of-00001.parquet
