import numpy as np
from .initialization import he_init
from .forward import forward_layer
from .backward import backward_layer
from .losses import binary_cross_entropy, binary_cross_entropy_backward

class NeuralNetwork:
    def __init__(self, layer_dims):
        self.params = {}
        self.layer_dims = layer_dims
        self.L = len(layer_dims) - 1
        self._init_params()

    def _init_params(self):
        for l in range(1, len(self.layer_dims)):
            self.params[f"W{l}"] = he_init(
                self.layer_dims[l-1], self.layer_dims[l]
            )
            self.params[f"b{l}"] = np.zeros((self.layer_dims[l], 1))

    def forward(self, X):
        self.cache = {"A0": X}
        A = X

        for l in range(1, self.L):
            A, Z = forward_layer(
                A, self.params[f"W{l}"], self.params[f"b{l}"], "relu"
            )
            self.cache[f"A{l}"], self.cache[f"Z{l}"] = A, Z

        AL, ZL = forward_layer(
            A, self.params[f"W{self.L}"], self.params[f"b{self.L}"], "sigmoid"
        )
        self.cache[f"A{self.L}"], self.cache[f"Z{self.L}"] = AL, ZL
        return AL

    def backward(self, Y):
        grads = {}
        AL = self.cache[f"A{self.L}"]
        dA = binary_cross_entropy_backward(AL, Y)

        for l in reversed(range(1, self.L + 1)):
            A_prev = self.cache[f"A{l-1}"]
            Z = self.cache[f"Z{l}"]
            activation = "sigmoid" if l == self.L else "relu"

            dA, dW, db = backward_layer(
                dA, Z, A_prev, self.params[f"W{l}"], activation
            )

            grads[f"dW{l}"] = dW
            grads[f"db{l}"] = db

        return grads

    def update(self, grads, lr):
        for l in range(1, self.L + 1):
            self.params[f"W{l}"] -= lr * grads[f"dW{l}"]
            self.params[f"b{l}"] -= lr * grads[f"db{l}"]

    def compute_loss(self, Y_hat, Y):
        return binary_cross_entropy(Y_hat, Y)