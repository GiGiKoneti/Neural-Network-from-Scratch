# Weight Initialization Analysis

## Objective
To study the effect of different weight initialization strategies on training stability
and convergence behavior.

## Initialization Methods
- Xavier Initialization
- He Initialization

## Experimental Setup
- Architecture: 2 → 64 → 32 → 1
- Activation: ReLU (hidden layers)
- Loss: Binary Cross-Entropy
- Learning rate: 0.05

## Observations
- Xavier initialization leads to slower convergence with ReLU activations.
- He initialization maintains variance across layers, enabling stable gradient flow.
- Poor initialization can cause exploding or vanishing gradients even with correct backpropagation.

## Conclusion
Initialization strategy must be aligned with activation functions.
He initialization is preferred for ReLU-based networks to ensure stable optimization.