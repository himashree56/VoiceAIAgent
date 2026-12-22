"""Retrieval-Augmented Generation (RAG) pipeline for VoxAssist policies."""

import os

# Prevent Windows OpenMP runtime aborts when faiss-cpu and torch load in the same process,
# and avoid slow/incompatible TensorFlow/Flax imports inside transformers.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
