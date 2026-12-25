# Project 06 — CNN + RNN Spatiotemporal PDE Surrogate (1D Navier–Stokes)

Part of the GDL Foundations series — a structured sequence of geometric deep learning projects built from scratch in Python.

**Series:** Phase 1 Foundations
1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate ← you are here
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

The viscous, isothermal, compressible Navier–Stokes equations in 1D evolve a density $\rho$ and a momentum $m = \rho u$ on a periodic domain $x \in [0, 1)$:

$$\frac{\partial \rho}{\partial t} + \frac{\partial m}{\partial x} = 0$$

$$\frac{\partial m}{\partial t} + \frac{\partial}{\partial x}\left(\frac{m^2}{\rho} + c^2 \rho\right) = \nu \frac{\partial^2 u}{\partial x^2}$$

with sound speed $c = 1$, viscosity $\nu = 0.01$ and pressure $p = c^2 \rho$. A surrogate is trained to map one frame $(\rho, m)$ to the next, then rolled forward on its own predictions for about 300 steps.

The question this project asks: does recurrent memory help a learned simulator? It is built three ways:

1. Finite-volume solver — the ground-truth physics engine
2. A ConvLSTM surrogate — convolutions in space, an LSTM state in time
3. A memoryless CNN baseline with a matched parameter count

**Short answer:** the ConvLSTM was more accurate at medium horizons but became unstable in long rollouts. The CNN stayed stable.

---

## Repository Structure

```
cnn_rnn_ns_surrogate/
├── solver.py        — Rusanov flux, viscous term, adaptive RK2, trajectory rollout
├── data.py          — initial conditions, dataset generation, normalization, window sampling
├── convlstm.py      — periodic conv1d, ConvLSTM cell, surrogate step
├── cnn_baseline.py  — memoryless 4-layer CNN with the same interface
├── train.py         — scan rollout, unrolled loss, training loop, checkpointing
├── rollout_eval.py  — long rollout, relative error, conservation drift
├── plots.py         — loss, error, space-time, snapshot and drift figures
└── run.py           — end-to-end entry point (smoke and full configs)
```

---

## Method 1 — Finite-Volume Solver

### The Mathematics

The state $U = (\rho, m)$ is stored on 128 cells. Each interface flux is the Rusanov (local Lax–Friedrichs) flux:

$$F_{i+1/2} = \frac{1}{2}\left(F(U_i) + F(U_{i+1})\right) - \frac{1}{2}\, a_{i+1/2}\left(U_{i+1} - U_i\right)$$

$$a_{i+1/2} = \max\left(|u_i| + c,\ |u_{i+1}| + c\right)$$

The viscous term uses a centered second difference of $u$, and time stepping is two-stage Heun (SSP-RK2). Because the convective part is in flux form and the viscous difference sums to zero on a periodic grid, total mass and momentum are conserved up to floating-point error.

### Stability

The timestep is recomputed at every substep:

$$\Delta t = \min\left(\frac{0.4\,\Delta x}{\max|u| + c},\ \frac{0.25\,\Delta x^2 \min \rho}{\nu}\right)$$

Snapshots are saved every 0.005 time units, 300 per trajectory.

### Initial Conditions

Random smooth periodic fields built from three Fourier modes:

$$\rho_0(x) = 1 + \sum_{k=1}^{3} a_k \sin(2\pi k x + \phi_k), \qquad u_0(x) = \sum_{k=1}^{3} b_k \sin(2\pi k x + \psi_k)$$

with $a_k \in [-0.3, 0.3]$, $b_k \in [-0.5, 0.5]$, uniform random phases, and $\rho_0$ clipped to at least 0.2.

### Dataset

1000 trajectories, split 80/10/10 by trajectory. Each channel is normalized using training-set statistics only. Training windows are sampled at random on the fly.

---

## Method 2 — ConvLSTM Surrogate

### Architecture

An encoder convolution (2 → 16 channels), a ConvLSTM cell with 32 hidden channels, and a two-layer decoder (32 → 32 → 2). All convolutions use kernel size 5 with periodic padding, matching the boundary conditions of the solver.

### The Cell

With encoded frame $x_t$, the four gates come from a single convolution over $[x_t, h_{t-1}]$:

$$c_t = \sigma(f_t + 1) \ \odot \ c_{t-1} + \sigma(i_t) \ \odot \ \tanh(g_t), \quad h_t = \sigma(o_t) \ \odot \ \tanh(c_t)$$

### Residual Prediction

The network predicts the change between frames:

$$\hat{U}_{t+1} = U_t + f_\theta(U_t, h_t)$$

---

## Method 3 — Memoryless CNN (Baseline)

Four convolution layers (2 → 60 → 60 → 60 → 2), kernel size 5, GELU activations and the same residual output. It has no hidden state.

Both models see ±8 cells per step and have nearly the same number of parameters, so the main difference between them is memory.

---

## Training

Training unrolls the model over 32-step windows. True frames are fed for the first $n_{\text{warm}}$ steps, then the model's own predictions.

| Phase | Epochs | $n_{\text{warm}}$ | Meaning |
|-------|--------|-------------------|---------|
| 1 | 100 | 32 | fully teacher-forced (one-step error) |
| 2 | 100 | 4 | mostly free-running |

Each epoch is 100 random batches of size 32. Both models were trained on a Google Colab T4 GPU.

---

## The Optimizer

Adam (`optax`) with learning rate `1e-3` and global-norm gradient clipping at 1.0. No learning-rate schedule.

---

## Results

Rollouts start from 8 true frames and then run freely to $t \approx 1.5$. Errors are relative L2 in physical units, averaged over the test trajectories.

| Model | Parameters | Val loss, epoch 200 | Final relative L2 error | Min ρ in rollout |
|-------|------------|---------------------|-------------------------|------------------|
| ConvLSTM | 36,498 | `4.99e-5` | `3.05` | `-12.6` |
| CNN | 37,382 | `1.18e-4` | `0.025` | `0.337` |

Validation loss is the 28-step free-running MSE on one random batch, in normalized units, so it is noisy.

### Rollout Error

![Rollout error vs time](figs/error_vs_time.png)

The ConvLSTM has lower error than the CNN up to about $t = 0.55$. After that its error grows exponentially, while the CNN levels off near 2.5%.

### Failure Mode

![Space-time density](figs/spacetime.png)

The ConvLSTM develops a grid-scale zigzag that grows until it swamps the solution and drives the density negative.

![Density snapshots](figs/snapshots.png)

### Conservation

![Conservation drift](figs/drift.png)

Neither network conserves mass or momentum by construction. Their drift is several orders of magnitude above the solver's.

### Training Curves

![Validation loss](figs/loss_curves.png)

The jump at step 10,000 is the switch from one-step to free-running loss. The dotted identity baseline (`2.87e-3`) is a one-step measure, so it is only comparable to phase 1.

### Is the Hidden State to Blame?

One hypothesis was that the hidden state drifts over rollouts much longer than the 32-step training windows. To test it, the state was reset to zero at fixed intervals during evaluation, with no retraining:

| Reset interval | Final relative L2 error | Min ρ |
|----------------|-------------------------|-------|
| 32 steps | `2.80` | `-11.0` |
| 64 steps | `2.91` | `-12.1` |
| never | `3.05` | `-12.6` |

Resetting barely helped, so an ageing hidden state is not the main cause. Why the ConvLSTM amplifies grid-scale error and the CNN does not remains open.

### Limitations and Future Work

- One seed and one configuration for each model.
- Validation uses a single random batch per epoch.
- Untested ideas: longer training unrolls, noise injection, a learning-rate schedule, and predicting fluxes to enforce conservation.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays / autodiff / GPU | `jax` |
| Optimizer | `optax` |
| Dataset I/O | `numpy` |
| Visualization | `matplotlib` |

The solver, convolution layers, ConvLSTM cell and training loop are written for this project, using JAX primitives for array operations.

---

## How to Run

```bash
pip install jax optax numpy matplotlib
python run.py
```

`run.py` ships with `SMOKE = True`, a tiny end-to-end check. Set `SMOKE = False` for the full run, with `PHASES = [(100, 32), (100, 4)]`. A GPU is strongly recommended.

The first run generates `burgers_ns_traj.npz` (the name is historical; the data is Navier–Stokes). Training writes `ckpt_*.pkl` files and resumes from them if interrupted. Delete them after changing the model or hyperparameters.

Produces `loss_curves.png`, `error_vs_time.png`, `spacetime.png`, `snapshots.png` and `drift.png`.
