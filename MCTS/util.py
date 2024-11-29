import numpy as np


def get_min_w(arr):
    masked_arr = arr[arr != 0]
    if len(masked_arr) == 0:
        return 0
    return np.min(masked_arr)

def get_min_pi_softmax(arr):
    masked_arr = arr[arr != 0]
    arr_softmax = softmax(masked_arr)
    return np.min(arr_softmax)

def softmax(x):
    # Subtract the max value for numerical stability
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)
