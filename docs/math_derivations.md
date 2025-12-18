# Mathematical Derivations — Backpropagation & Optimization

## Network Definition
For a given layer `l`:

Z⁽ˡ⁾ = W⁽ˡ⁾ A⁽ˡ⁻¹⁾ + b⁽ˡ⁾  
A⁽ˡ⁾ = g(Z⁽ˡ⁾)

Where:
- W⁽ˡ⁾ ∈ ℝ^(n_l × n_{l-1})
- b⁽ˡ⁾ ∈ ℝ^(n_l × 1)
- g(·) is the activation function

---

## Loss Function (Binary Cross-Entropy)

L = −(1/m) Σ [ y log(ŷ) + (1 − y) log(1 − ŷ) ]

---

## Backpropagation — Core Idea
Backpropagation applies the chain rule to compute gradients efficiently
from the output layer back to the input layer.

---

## Output Layer Gradients (Sigmoid + BCE)

dL/dZ⁽ᴸ⁾ = ŷ − y

This simplification arises from combining sigmoid activation with
binary cross-entropy loss.

---

## Weight & Bias Gradients

dW⁽ˡ⁾ = (1/m) · dZ⁽ˡ⁾ · A⁽ˡ⁻¹ᵀ⁾  
db⁽ˡ⁾ = (1/m) · Σ dZ⁽ˡ⁾

---

## Hidden Layer Gradients

dA⁽ˡ⁻¹⁾ = W⁽ˡᵀ⁾ · dZ⁽ˡ⁾  

For ReLU activation:

dZ⁽ˡ⁻¹⁾ = dA⁽ˡ⁻¹⁾ ⊙ 𝟙(Z⁽ˡ⁻¹⁾ > 0)

---

## Gradient Descent Update Rule

W⁽ˡ⁾ ← W⁽ˡ⁾ − α · dW⁽ˡ⁾  
b⁽ˡ⁾ ← b⁽ˡ⁾ − α · db⁽ˡ⁾  

Where α is the learning rate.

---

## Gradient Checking
To verify correctness:

∂J/∂θ ≈ [ J(θ + ε) − J(θ − ε) ] / (2ε)

This numerical approximation is used to validate analytical gradients
computed via backpropagation.

---

## Summary
The derivations implemented in this project strictly follow
first-principle calculus and linear algebra, ensuring correctness,
interpretability, and alignment with theoretical foundations of
neural network optimization.