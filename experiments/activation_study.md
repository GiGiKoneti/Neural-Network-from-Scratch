# Activation Function Study

## Objective
To analyze how different activation functions affect gradient flow, convergence speed,
and learning stability in a fully connected neural network trained from scratch.

## Activations Studied
- ReLU
- Sigmoid (hidden layers)

## Experimental Setup
- Architecture: 2 → 64 → 32 → 1
- Loss: Binary Cross-Entropy
- Optimizer: Gradient Descent
- Dataset: Non-linearly separable toy dataset
- Initialization: He initialization
- Learning rate: 0.05

## Observations
- ReLU enables faster convergence due to reduced vanishing gradient effects.
- Sigmoid in hidden layers leads to slower learning and early saturation.
- Gradient flow is significantly healthier with ReLU, especially in deeper layers.

## Conclusion
ReLU is better suited for hidden layers in deep networks due to its non-saturating nature.
Sigmoid is best reserved for output layers in binary classification tasks.