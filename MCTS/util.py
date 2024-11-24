import numpy as np


def get_min(arr):
    masked_arr = arr[arr != 0]
    if len(masked_arr) == 0:
        return 0
    return np.min(masked_arr)
