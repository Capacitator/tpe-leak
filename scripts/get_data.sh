#!/bin/sh
# ~188 MB. LFW, mirrored on Hugging Face with identity labels.
set -e
cd "$(dirname "$0")/../data"
# -f plus the .part file: an HTTP error or a half download must not
# get left behind as lfw-train.parquet, or we never fetch it again
if [ ! -f lfw-train.parquet ]; then
  curl -fL -o lfw-train.parquet.part \
    https://huggingface.co/datasets/logasja/lfw/resolve/main/data/train-00000-of-00001.parquet
  mv lfw-train.parquet.part lfw-train.parquet
fi
