# Project 02 — RNN/LSTM Reduced-Order Dynamics Model (0D Plasma Energy Balance)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model ← you are here
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

A simplified 0D tokamak model couples density $n$ and temperature $T$, driven by external heating $P_{heat}(t)$, with an ITER89P-style confinement time:

```math
\frac{dn}{dt} = S_p - \frac{n}{\tau_p}, \qquad \frac{dT}{dt} = \frac{P_{heat}(t)}{n \, c_v} - \frac{T}{\tau_E(n, T)}, \qquad \tau_E(n, T) = C \, I^a B^b n^c T^d
```

Since $\tau_E$ depends on the states it damps, the system has nonlinear feedback: higher $T$ shortens $\tau_E$, increasing energy loss and pulling $T$ back down.

An LSTM learns the discrete-time transition $(h_{t-1}, x_t) \to h_t$, is rolled out autoregressively, and is compared against RK4 to see where and how fast error compounds.

---

## Repository Structure

```
plasma_lstm/
├── physics.py    — tau_E scaling law, ODE right-hand side, RK4 integrator, default_params
├── forcing.py    — step/ramp/sinusoid P_heat(t) generators, randomized sampler
├── data.py       — trajectory generation, splits, normalization, windowing
├── lstm.py       — LSTM cell with explicit gates, lax.scan forward pass, predict
├── train.py      — MSE loss, optax train step, training loop
├── rollout.py    — autoregressive rollout, ground-truth comparison
├── evaluate.py   — trajectory/phase-space/error plots, stiffness-vs-error analysis
├── main.py       — end-to-end orchestration and config
└── figs/         — output plots
```

---

## Method 1 — RK4 Ground Truth

### Normalized Units

All quantities are dimensionless and $O(1)$, avoiding badly scaled gradients. The default fixed point is $n^* = S_p \tau_p = 1$, $T^* = 1$. A constant-forcing run started there stays with zero drift, and perturbed states relax back smoothly.

### Integration

`rk4_step` is classical 4th-order Runge-Kutta, and `simulate` loops it into a $(t, n, T)$ trajectory. `derivatives` returns a NumPy array so that `state + dt/2 * k1` is elementwise.

### Forcing Signals

Step, ramp and sinusoid forcings give the system its time-varying dynamics, with $P_{heat} \geq 0$ throughout. Step forcing can start at zero power, giving the widest excursions in $T$ (down to ~0.12–0.17), kept for dynamic-range variety.

---

## Method 2 — LSTM Surrogate

### Gates

```math
\begin{aligned}
f_t &= \sigma(x_t W_{fx} + h_{t-1} W_{fh} + b_f) \\
i_t &= \sigma(x_t W_{ix} + h_{t-1} W_{ih} + b_i) \\
\tilde{c}_t &= \tanh(x_t W_{cx} + h_{t-1} W_{ch} + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
o_t &= \sigma(x_t W_{ox} + h_{t-1} W_{oh} + b_o) \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
```

A linear projection maps $h_t \to (n, T)$. Sequences run through `jax.lax.scan` and are batched with `jax.vmap` (`in_axes=(None, 0)`) inside the loss. Gate sign conventions were checked by driving inputs to saturation.

### Autoregressive Rollout

Predicted $(n, T)$ are fed back in normalized space and denormalized once at the end. $P_{heat}$ is an exogenous input, so it always comes from the true forcing sequence.

---

## The Optimizer

`optax.adam` on one-step-ahead, teacher-forced MSE, with a JIT-compiled step using `jax.value_and_grad`.

---

## Results

| Config | Train Traj. | Epochs | Train / Val Loss | Rollout MSE | Stiffness Correlation |
|--------|-------------|--------|------------------|-------------|-----------------------|
| Smoke test | 50 | 50 | 6e-6 / 2e-6 | 0.067 (1 traj.) | -0.79 (1 traj., confounded) |
| Mid-scale | 50 | 50 | — | 0.040 (8 traj.) | -0.31 (pooled) |
| Full run | 150 | 100 | 1e-6 / 1e-6 | 0.162 (10 traj.) | -0.34 (pooled) |

- **One-step prediction is essentially solved.** Loss falls from $O(10^{-2})$ to $O(10^{-6})$ within ~5–10 epochs, with no overfitting gap.
- **Rollout error grows exponentially, then saturates.** The log-scale plot is roughly linear from about 0.2 to 0.45 of the rollout horizon before flattening.
- **The single-trajectory stiffness correlation was mostly a time confound.** $|dT/dt|$ decays with step index ($r = -0.96$) while error grows ($r = +0.57$). Pooling over 8–10 trajectories gave a stable -0.31 to -0.34, a secondary effect.
- **The dominant failure is trend overconfidence.** Predictions leave the true path early and continue in a self-consistent but wrong direction (e.g. $T$ overshooting to ~1.62 while the truth declined toward ~1.19). This motivates physics-informed and continuous-time approaches such as Neural ODEs.

---

## Plots

![Density and temperature over time, LSTM vs RK4](figs/trajectory_comparison.png)

*$n(t)$ and $T(t)$: LSTM rollout vs RK4.*

![Phase portrait in the n-T plane](figs/phase_space.png)

*$n$–$T$ phase portrait, showing how the rollout departs from the true path.*

![Rollout error over time on a log scale](figs/error_vs_time.png)

*Rollout error vs time (log scale).*

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays / numerics | `numpy` |
| Autodiff, JIT, `lax.scan`, `vmap` | `jax` |
| Optimizer | `optax` |
| Visualization | `matplotlib` |

The RK4 integrator, forcing generators, data pipeline and LSTM gates are implemented from scratch. Only the optimizer is off-the-shelf.

---

## How to Run

```bash
python main.py
```

Also prints pooled rollout MSE and stiffness-correlation statistics across the test set.
