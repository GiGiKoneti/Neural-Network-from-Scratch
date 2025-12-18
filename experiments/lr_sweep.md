# Learning Rate Sweep

## Objective
To analyze the sensitivity of gradient descent optimization to learning rate selection.

## Learning Rates Tested
- 0.001
- 0.01
- 0.05
- 0.1

## Experimental Setup
- Architecture: 2 → 64 → 32 → 1
- Activation: ReLU
- Initialization: He
- Loss: Binary Cross-Entropy

## Observations
- Very small learning rates converge slowly and require many epochs.
- High learning rates cause oscillations and unstable loss behavior.
- Moderate learning rates achieve the best trade-off between speed and stability.

## Conclusion
Learning rate is a critical hyperparameter.
Empirical tuning is essential even when theoretical gradients are correct.