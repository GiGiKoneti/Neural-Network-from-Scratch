import numpy as np

def binary_cross_entropy(y_hat, y):
    m = y.shape[1]
    return -np.mean(
        y * np.log(y_hat + 1e-8) + (1 - y) * np.log(1 - y_hat + 1e-8)
    )

def binary_cross_entropy_backward(y_hat, y):
    return -(y / (y_hat + 1e-8) - (1 - y) / (1 - y_hat + 1e-8))