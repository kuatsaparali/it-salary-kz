"""Frozen multilingual-e5-base embeddings of IT vacancy texts (first 256 tokens, no fine-tuning).

Usage: python src/embed_it.py data/it_prepared.parquet data/it_emb_e5.npy
"""
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

df = pd.read_parquet(sys.argv[1], columns=["text"])
model = SentenceTransformer("intfloat/multilingual-e5-base", device="mps" if torch.backends.mps.is_available() else "cpu")
model.max_seq_length = 256
emb = model.encode(("query: " + df.text).tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
assert emb.shape == (len(df), 768) and np.isfinite(emb).all()
np.save(sys.argv[2], emb)
print(emb.shape)
