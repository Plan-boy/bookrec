import numpy as np
import pandas as pd


def normalize_text(s):
    if pd.isna(s):
        return ''
    return str(s).strip().lower()


def top_k(arr, k):
    idx = np.argpartition(arr, -k)[-k:]
    return idx[np.argsort(-arr[idx])]
