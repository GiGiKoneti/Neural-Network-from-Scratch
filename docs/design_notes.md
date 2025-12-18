# Design Notes — Neural Network from Scratch

## Design Philosophy
This project prioritizes clarity, correctness, and mathematical transparency over
framework abstraction. Every component of the neural network is implemented explicitly
to expose the mechanics of learning.

The goal is not performance optimization, but deep understanding and reproducibility.

---

## Modular Architecture
The codebase is organized into independent modules:
- `activations.py`: Non-linear transformations and their gradients
- `losses.py`: Objective functions and analytical derivatives
- `forward.py` / `backward.py`: Layer-wise propagation logic
- `optimizers.py`: Parameter update rules
- `model.py`: High-level neural network abstraction

This separation enables easier debugging, experimentation, and extension.

---

## Choice of Activations
- ReLU is used in hidden layers to mitigate vanishing gradients.
- Sigmoid is used in the output layer for binary classification.
- Activations are paired with compatible initialization strategies.

---

## Initialization Strategy
He initialization is chosen for ReLU-based layers to preserve variance across depth.
This reduces gradient instability and improves convergence behavior.

---

## Optimization Approach
Stochastic Gradient Descent is implemented explicitly to expose:
- Gradient flow
- Learning rate sensitivity
- Convergence dynamics

Advanced optimizers are intentionally omitted to avoid masking core behavior.

---

## Numerical Stability
- Small epsilon values are added to logarithmic operations.
- Softmax is implemented using max-shifting to prevent overflow.
- Gradient checking is included to validate analytical derivatives.

---

## Reproducibility
- Deterministic data generation
- Modular training loops
- Container-ready structure

This design ensures consistent experimental outcomes and clean extensibility.

---

## Future Extensions
- Softmax + categorical cross-entropy
- Adam and momentum optimizers
- Regularization (L2, dropout)
- Deeper architectures and residual connections