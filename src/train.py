from .model import NeuralNetwork

def train(X, Y, layers, lr=0.01, epochs=1000):
    model = NeuralNetwork(layers)

    for i in range(epochs):
        Y_hat = model.forward(X)
        loss = model.compute_loss(Y_hat, Y)
        grads = model.backward(Y)
        model.update(grads, lr)

        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {loss:.4f}")

    return model