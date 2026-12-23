"""Feature matrices for the IT salary models. Everything that is learned (encoder, PCA) is fitted on train only."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder

CAT = ["role", "level", "format", "english", "city", "experience", "employment", "gross"]


def encoder(train):
    return OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False).fit(train[CAT])


def structured(df, ohe):
    num = ["month"] + [c for c in df if c.startswith("sk_")] + ["n_skills"]
    return np.hstack([ohe.transform(df[CAT]), df[num].to_numpy(float)]), num


def load():
    """df, row numbers by split, structured matrix S, S + 64 PCA components of e5 embeddings, original feature of each column."""
    df = pd.read_parquet("data/it_prepared.parquet").reset_index(drop=True)
    emb = np.load("data/it_emb_e5.npy")
    assert len(emb) == len(df)
    ix = {s: np.flatnonzero(df.split == s) for s in ("train", "val", "test")}
    tr = ix["train"]
    ohe = encoder(df.loc[tr])
    S, num = structured(df, ohe)
    group = [c for c, k in zip(CAT, ohe._n_features_outs) for _ in range(k)] + num
    E = PCA(64, random_state=0).fit(emb[tr]).transform(emb)
    assert len(group) == S.shape[1]
    return df, ix, S, np.hstack([S, E]), group + ["text"] * 64
