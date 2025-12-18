import numpy as np
from sklearn.datasets import make_moons

def load_data(n_samples=500):
    X, y = make_moons(n_samples=n_samples, noise=0.2)
    return X.T, y.reshape(1, -1)