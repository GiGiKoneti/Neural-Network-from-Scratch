import numpy as np

def he_init(in_dim, out_dim):
    return np.random.randn(out_dim, in_dim) * np.sqrt(2 / in_dim)

def xavier_init(in_dim, out_dim):
    return np.random.randn(out_dim, in_dim) * np.sqrt(1 / in_dim)