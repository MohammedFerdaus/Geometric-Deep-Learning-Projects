# Project 01 — CNN Surrogate PDE (Heat Equation)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate ← you are here
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

The 2D heat equation with fixed (Dirichlet) boundaries and a smooth initial field:

```math
\frac{\partial u}{\partial t} = \alpha \nabla^2 u, \quad (x, y) \in [0, H] \times [0, W]
```

A CNN learns the solution operator, replacing an 8-step explicit finite-difference (FD) rollout with a single forward pass. The project compares:

1. An explicit FD solver (ground truth)
2. A single-layer linear CNN (correctness check against the known stencil)
3. A deep multi-channel CNN surrogate

---

## Repository Structure

```
heat_cnn_surrogate/
├── fd_solver.py   — stability limit, Laplacian stencil, BC, rollout, IC generation
├── autograd.py    — Tensor, ops, im2col/col2im conv2d, SGD (reverse-mode autodiff)
├── dataset.py     — build_dataset, train_test_split, batch_iterator
├── model.py       — CNNSurrogate (generic conv stack)
├── train.py       — training loop, boundary-overwrite helper
├── evaluate.py    — metrics, kernel and rollout comparisons, plots
├── gradcheck.py   — numerical gradient checker and op test suite
├── test.py        — end-to-end run: build data, train deep CNN, compare with FD, plot
└── figs/          — output plots
```

---

## Method 1 — Finite-Difference Solver

### Discretization

Explicit Euler with the 5-point Laplacian stencil, re-fixing the boundary after every step:

```math
u_{i,j}^{n+1} = u_{i,j}^{n} + \alpha \Delta t \, \nabla^2 u_{i,j}^{n}, \qquad \nabla^2 u_{i,j} \approx \frac{u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4u_{i,j}}{\Delta x^2}
```

One step is a fixed 3×3 convolution, so a learned 3×3 CNN layer is structurally identical to one physics timestep.

### Stability

Von Neumann analysis gives the timestep bound:

```math
\Delta t \leq \frac{1}{2\alpha\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)}
```

On a square grid this is $\alpha \Delta t / \Delta x^2 \leq 0.25$. `choose_stable_dt` applies a safety factor, since an unstable timestep can produce invalid data for many steps without any NaN or crash.

### Initial Conditions

Sums of 2D Gaussian bumps with random center, amplitude and width. Width scales with grid size, which keeps fields smooth rather than spiky.

---

## Method 2 — Single-Layer CNN (Correctness Check)

One conv layer with no activation, trained on one-step FD data, has exactly the capacity to recover the true kernel:

```math
K_{\text{true}} = \frac{\alpha \Delta t}{\Delta x^2}
\begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}
+
\begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{bmatrix}
```

Recovering it validates data generation, conv2d, autodiff and training end to end.

**Identifiability:** low loss does not guarantee exact recovery. On smooth, low-frequency data many nearby kernels fit almost equally well, so near-zero loss (not an exact match) was the pass criterion.

---

## Method 3 — Deep CNN Surrogate

Four layers, 8 channels, 5×5 kernels, mapping the initial field directly to the field 8 timesteps later.

---

## Autograd Engine

A small reverse-mode engine, built to be reused across the series. Each `Tensor` stores its parents (`_prev`) and a local gradient rule (`_backward`). `Tensor.backward()` topologically sorts the graph, seeds the output gradient with 1 and walks it in reverse, accumulating with `+=` to handle fan-out.

| Operation | Backward |
|-----------|----------|
| $a + b$ | $\bar{a} \mathrel{+}= \bar{v}$, $\bar{b} \mathrel{+}= \bar{v}$ (shape-reduced under broadcasting) |
| $a \cdot b$ | $\bar{a} \mathrel{+}= \bar{v} b$, $\bar{b} \mathrel{+}= \bar{v} a$ |
| $a \,@\, b$ | $\bar{a} \mathrel{+}= \bar{v} b^T$, $\bar{b} \mathrel{+}= a^T \bar{v}$ |
| $\text{relu}(a)$ | $\bar{a} \mathrel{+}= \bar{v} \cdot \mathbb{1}[a > 0]$ |
| $\text{reshape}(a)$ | $\bar{a} \mathrel{+}= \bar{v}.\text{reshape}(a.\text{shape})$ |
| $\text{mean}((a-y)^2)$ | $\bar{a} \mathrel{+}= \bar{v} \cdot 2(a-y)/n$ |

**Convolution:** `im2col` unfolds receptive fields into columns, reducing `conv2d` to one matrix multiply. `col2im` scatter-adds gradients back, because overlapping windows share input pixels.

**Gradient checks:** all 30 checks (14 test cases: broadcasting, matmul, multi-stride/padding and multichannel conv, fan-out, end-to-end) passed against central differences ($\epsilon = 10^{-5}$), with relative errors of $10^{-10}$ to $10^{-13}$.

---

## The Optimizer

Plain SGD, sufficient at this scale:

```math
\theta_i \leftarrow \theta_i - \eta \, \bar{\theta}_i
```

---

## Results

| Model | Task | Train Loss | Val Loss | Notes |
|-------|------|------------|----------|-------|
| Single-layer CNN | 1-step | ~3.0e-4 (small-scale test) | — | Kernel matches the stencil's sign/magnitude pattern |
| Deep CNN | 8-step, one pass | 3.9e-4 | 2.3e-4 | 75 epochs, `lr=0.03`; no systematic spatial bias |

---

## Plots

![Initial field, FD ground truth, CNN prediction and absolute error](figs/diffusion_comparison.png)

*Initial field, FD ground truth, CNN prediction and absolute error. The prediction visually matches the solver, and error stays low in magnitude.*

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays / numerics | `numpy` |
| Visualization | `matplotlib` |

Autodiff, convolution, optimizer, FD solver and CNN are all implemented from scratch.

---

## How to Run

```bash
python gradcheck.py   # must pass first
python test.py
```
