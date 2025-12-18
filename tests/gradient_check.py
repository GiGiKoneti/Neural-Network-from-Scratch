import numpy as np

def gradient_check(model, X, Y, epsilon=1e-7):
    Y_hat = model.forward(X)
    grads = model.backward(Y)

    for key in model.params:
        param = model.params[key]
        grad = grads["d" + key]

        for i in range(min(5, param.size)):
            idx = np.unravel_index(i, param.shape)
            original = param[idx]

            param[idx] = original + epsilon
            loss_plus = model.compute_loss(model.forward(X), Y)

            param[idx] = original - epsilon
            loss_minus = model.compute_loss(model.forward(X), Y)

            param[idx] = original
            grad_approx = (loss_plus - loss_minus) / (2 * epsilon)

            print(f"{key}{idx}: approx={grad_approx:.6f}, backprop={grad[idx]:.6f}")