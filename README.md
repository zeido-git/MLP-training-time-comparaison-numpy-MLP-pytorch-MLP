# Training Time Benchmark: NumPy (from scratch) vs PyTorch

This project compares the training time performance of the same multi-layer perceptron (**MLP**) implemented in two different ways:
1. **NumPy (from scratch)**: forward pass and backpropagation written manually.
2. **PyTorch**: implemented with `nn.Module`, `nn.MSELoss`, autograd, and `torch.optim.SGD`.

The goal is to observe how dataset size reverses the speed ranking between both implementations.

## Architecture and Hyperparameters

Both implementations learn the function $y = x^2$ over $[-2, 2]$ with the same configuration:
- Architecture: `1` input → `1` hidden layer of `2` neurons (`ReLU`) → `1` linear output
- Loss function: MSE (Mean Squared Error)
- Optimizer: gradient descent (`lr = 0.02`)
- Epochs: `20,000` (note: the NumPy loop uses `range(epochs + 1)`, i.e., 20,001 iterations)
- Initialization: although both scripts set a seed of `0`, the two MLPs do **not** start with the same initial weights or biases during the comparison (`torch.nn.Linear` and `np.random.default_rng.standard_normal` initialize parameters differently)

## Results

### 1. Small Dataset (`small_dataset.py` — 100 points)

![Training Time Comparison: Same MLP in Two Implementations (with the same SMALL dataset)](training-time-comparison-small-dataset.png)

- **Fastest**: **NumPy (from scratch)**
- **Slowest**: **PyTorch**

### 2. Large Dataset (`large_dataset.py` — 100,000 points)

![Training Time Comparison: Same MLP in Two Implementations (with the same big dataset)](training-time-comparison-large-dataset.png)

- **Fastest**: **PyTorch**
- **Slowest**: **NumPy (from scratch)**

## Analysis

- **On the small dataset**, NumPy is faster than PyTorch. At this scale, matrix math is small, so PyTorch's per-epoch overhead dominates (building the autograd graph, calling `zero_grad()`, `backward()`, and `step()`).
- **On the large dataset**, the ranking flips: PyTorch becomes faster than NumPy. Tensor compute outweighs autograd overhead, allowing PyTorch to benefit more from its optimized C++/ATen kernels and multithreading.
