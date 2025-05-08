import numpy as np


def get_min(arr):
    masked_arr = arr[arr != 0]
    if len(masked_arr) == 0:
        return 0
    return np.min(masked_arr)


def get_avg(arr):
    masked_arr = arr[arr != 0]
    if len(masked_arr) == 0:
        return 0
    return np.mean(masked_arr)


def softmax(x):
    # Subtract the max value for numerical stability
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def masked_softmax(x):
    mask = x != 0
    masked_x = x[mask]
    softmax_value = softmax(masked_x)
    ret = np.zeros_like(x, dtype=x.dtype)
    ret[mask] = softmax_value
    return ret
