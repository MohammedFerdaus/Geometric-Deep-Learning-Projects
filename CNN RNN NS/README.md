# Project 06 — CNN + RNN Spatiotemporal PDE Surrogate (1D Navier–Stokes)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python with JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate ← you are here
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

1D viscous, isothermal, compressible Navier–Stokes for density $\rho$ and momentum $m = \rho u$ on a periodic domain $x \in [0, 1)$:

```math
\frac{\partial \rho}{\partial t} + \frac{\partial m}{\partial x} = 0, \qquad \frac{\partial m}{\partial t} + \frac{\partial}{\partial x}\left(\frac{m^2}{\rho} + c^2 \rho\right) = \nu \frac{\partial^2 u}{\partial x^2}
```

with $c = 1$ and $\nu = 0.01$. A surrogate maps one frame to the next, then runs on its own predictions for ~300 steps.

**Question:** does recurrent memory help a learned simulator? **Short answer:** the ConvLSTM was more accurate at medium horizons but unstable in long rollouts, while a memoryless CNN stayed stable.

---

## Repository Structure

```
cnn_rnn_ns_surrogate/
├── solver.py        — Rusanov flux, viscous term, adaptive RK2, rollout
├── data.py          — initial conditions, dataset, normalization, window sampling
├── convlstm.py      — periodic conv1d, ConvLSTM cell, surrogate step
├── cnn_baseline.py  — memoryless 4-layer CNN
├── train.py         — scan rollout, unrolled loss, training, checkpointing
├── rollout_eval.py  — long rollout, relative error, conservation drift
├── plots.py         — loss, error, space-time, snapshot and drift figures
├── run.py           — end-to-end entry point (smoke and full configs)
└── figs/            — output plots
```

---

## Method 1 — Finite-Volume Solver

### Discretization

The state $U = (\rho, m)$ lives on 128 cells, with Rusanov interface fluxes:

```math
F_{i+1/2} = \frac{1}{2}\left(F(U_i) + F(U_{i+1})\right) - \frac{1}{2}\, a_{i+1/2}\left(U_{i+1} - U_i\right), \qquad a_{i+1/2} = \max\left(|u_i| + c,\ |u_{i+1}| + c\right)
```

Viscosity uses a centered difference, and time stepping is Heun (SSP-RK2). Mass and momentum are conserved to floating-point error.

### Stability

```math
\Delta t = \min\left(\frac{0.4\,\Delta x}{\max|u| + c},\ \frac{0.25\,\Delta x^2 \min \rho}{\nu}\right)
```

The timestep is recomputed every substep, and 300 snapshots are saved per trajectory, 0.005 apart.

### Dataset

1000 trajectories (80/10/10 split by trajectory), normalized per channel with training statistics. Initial conditions are three random Fourier modes:

```math
\rho_0(x) = 1 + \sum_{k=1}^{3} a_k \sin(2\pi k x + \phi_k), \qquad u_0(x) = \sum_{k=1}^{3} b_k \sin(2\pi k x + \psi_k)
```

with $a_k \in [-0.3, 0.3]$, $b_k \in [-0.5, 0.5]$, random phases and $\rho_0 \geq 0.2$ (clipped).

---

## Method 2 — ConvLSTM Surrogate

An encoder convolution (2 → 16), a ConvLSTM cell (32 hidden channels) and a two-layer decoder (32 → 32 → 2), all with kernel size 5 and periodic padding. The gates come from one convolution over $[x_t, h_{t-1}]$:

$$c_t = \sigma(f_t + 1) \ \odot \ c_{t-1} + \sigma(i_t) \ \odot \ \tanh(g_t), \quad h_t = \sigma(o_t) \ \odot \ \tanh(c_t)$$


The network predicts the change between frames:

$$\hat{U}_{t+1} = U_t + f_\theta(U_t, h_t)$$

---

## Method 3 — Memoryless CNN Baseline

Four convolutions (2 → 60 → 60 → 60 → 2), kernel size 5, GELU and the same residual output, with no hidden state. Both models see ±8 cells per step and have similar parameter counts, so the main difference is memory.

---

## The Optimizer

Adam (`optax`), learning rate 1e-3, global-norm clipping at 1.0, no schedule. Models unroll over 32-step windows, fed true frames for $n_{\text{warm}}$ steps and their own predictions after.

| Phase | Epochs | $n_{\text{warm}}$ | Mode |
|-------|--------|-------------------|------|
| 1 | 100 | 32 | Teacher-forced (one-step error) |
| 2 | 100 | 4 | Mostly free-running |

Each epoch is 100 random batches of 32, trained on a Colab T4 GPU.

---

## Results

Rollouts start from 8 true frames and run freely to $t \approx 1.5$. Errors are relative L2 in physical units, averaged over test trajectories.

| Model | Parameters | Val Loss (epoch 200) | Final Rel. L2 | Min ρ |
|-------|------------|----------------------|---------------|-------|
| ConvLSTM | 36,498 | 4.99e-5 | 3.05 | -12.6 |
| CNN | 37,382 | 1.18e-4 | 0.025 | 0.337 |

Validation loss is normalized 28-step free-running MSE on one random batch, so it is noisy.

### Findings

- **ConvLSTM wins early, then diverges:** lower error until $t \approx 0.55$, then exponential growth. The CNN levels off near 2.5%.
- **Failure mode:** a grid-scale zigzag grows until it swamps the solution and drives density negative.
- **Conservation:** neither network enforces it, and drift is orders of magnitude above the solver's.

### Is the Hidden State to Blame?

The hidden state was reset to zero at fixed intervals during evaluation, without retraining:

| Reset Interval | Final Rel. L2 | Min ρ |
|----------------|---------------|-------|
| 32 steps | 2.80 | -11.0 |
| 64 steps | 2.91 | -12.1 |
| Never | 3.05 | -12.6 |

Resetting barely helped, so an ageing hidden state is not the main cause. Why only the ConvLSTM amplifies grid-scale error remains open.

---

## Plots

![Validation loss curves](figs/loss_curves.png)

*Validation loss. The jump at step 10,000 is the switch to free-running loss, so the dotted identity baseline (2.87e-3, one-step) applies to phase 1 only.*

![Rollout error vs time](figs/error_vs_time.png)

*Rollout error vs time.*

![Space-time density](figs/spacetime.png)

*Space-time density.*

![Density snapshots](figs/snapshots.png)

*Density snapshots.*

![Conservation drift](figs/drift.png)

*Mass and momentum drift.*

---

## Known Limitations

- One seed and one configuration per model.
- Validation uses a single random batch per epoch.
- Untested: longer unrolls, noise injection, a learning-rate schedule, and flux prediction to enforce conservation.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays / autodiff / GPU | `jax` |
| Optimizer | `optax` |
| Dataset I/O | `numpy` |
| Visualization | `matplotlib` |

The solver, convolutions, ConvLSTM cell and training loop are written for this project on JAX array primitives.

---

## How to Run

```bash
pip install jax optax numpy matplotlib
python run.py
```

`SMOKE = True` (the default) runs a tiny end-to-end check. For the full run, set `SMOKE = False` with `PHASES = [(100, 32), (100, 4)]`, ideally on a GPU.

The first run generates `burgers_ns_traj.npz` (historical name; the data is Navier–Stokes). Training resumes from `ckpt_*.pkl`, so delete those after changing the model or hyperparameters.
