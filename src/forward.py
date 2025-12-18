from .activations import relu, sigmoid

def linear_forward(A, W, b):
    return W @ A + b

def forward_layer(A_prev, W, b, activation):
    Z = linear_forward(A_prev, W, b)
    if activation == "relu":
        A = relu(Z)
    elif activation == "sigmoid":
        A = sigmoid(Z)
    else:
        raise ValueError("Unsupported activation")
    return A, Z