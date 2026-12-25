# Project 04 — E(3)-Equivariant Network (Rotation-Equivariant Force Field)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field ← you are here
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

A 13-atom Lennard-Jones cluster (LJ13, the icosahedral magic number):

```math
V(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right], \qquad E(x) = \sum_{i \lt j} V(\|x_i - x_j\|), \qquad F_i = -\nabla_{x_i} E
```

A network predicts per-atom forces from positions, with the physical symmetries holding by construction and verified numerically:

```math
E(Rx + t) = E(x), \qquad F(Rx + t) = R\,F(x), \qquad F(\pi x) = \pi F(x)
```

---

## Repository Structure

```
egnn_force_field/
├── lj.py                 — LJ energy and forces, velocity Verlet, MD rollout, cluster relaxation
├── data.py               — trajectory generation, dataset build, normalization, splits
├── egnn.py               — EGNN layer, radial basis features, energy and force heads
├── train.py              — loss, hand-written Adam, jitted train step, training loop
├── equivariance_test.py  — rotation/reflection/translation/permutation tests
├── md_rollout.py         — learned vs true LJ MD: energy drift, divergence, force error
├── plots.py              — training, parity, energy and rollout plots
├── run.py                — config, dataset caching, stage runner
└── figs/                 — output plots
```

---

## Method 1 — Lennard-Jones Ground Truth

### Forces

In reduced units ($\varepsilon = \sigma = 1$):

```math
F_{ij} = 24\varepsilon\,\frac{2(\sigma/r)^{12} - (\sigma/r)^{6}}{r^{2}}\,(x_i - x_j)
```

The code uses only $r^2$, avoiding the infinite square-root gradient at zero distance. The identity is added to $r^2$ before inversion and the diagonal masked afterward, so no NaNs leak into the backward pass.

Analytic forces match `-jax.grad(lj_energy)` to $2.7\times10^{-15}$ (float64), and relaxation reaches the known LJ13 ground state, $E = -44.3268$.

### Dynamics and Dataset

Velocity Verlet (symplectic, time-reversible) runs inside `jax.lax.scan`. Twenty trajectories of 20,000 steps start from the relaxed icosahedron with Maxwell-Boltzmann velocities ($kT = 0.3$, no center-of-mass drift). Dropping 1,000 burn-in steps and keeping every 20th frame gives 19,020 snapshots, split 80/10/10.

Energies (mean-shifted) and forces share one scale, which keeps $F = -\partial E/\partial x$ consistent.

---

## Method 2 — EGNN

### Layer

Each atom has invariant features $h_i$ and position $x_i$, on a fully connected graph:

```math
\begin{aligned}
m_{ij} &= \phi_e\!\left(h_i, h_j, \mathrm{rbf}(\lVert x_i - x_j \rVert)\right) \\
x_i' &= x_i + \frac{1}{N-1}\sum_{j\neq i} (x_i - x_j)\,\phi_x(m_{ij}) \\
h_i' &= h_i + \phi_h\!\left(h_i, \frac{1}{N-1}\sum_{j\neq i} m_{ij}\right)
\end{aligned}
```

$\phi_e, \phi_x, \phi_h$ are small SiLU MLPs.

### Why It Is Exactly Equivariant

MLP inputs are only features and distances, so every scalar is invariant. Positions update only through $(x_i - x_j)$ times an invariant scalar, which rotates with the input. This covers reflections (E(3), not just SE(3)) and holds for any weights, trained or not.

### Force Heads

| Head | Forces | Conservative? |
|------|--------|---------------|
| Autodiff | $F = -\nabla_x E_\theta$, from an invariant scalar energy | Yes |
| Direct | $F_i = x_i^{(L)} - x_i^{(0)}$, the net coordinate update | No |

The autodiff head (NequIP/MACE-style) needs second derivatives in training, hence smooth SiLU rather than ReLU.

### Fixing a Stalled First Version

Feeding raw $r^2$ into $\phi_e$ stalled at 0.73 validation force MAE (near-zero predictions), and MD atoms passed through each other, reaching true energies of $\sim10^{14}$. Two changes fixed it without losing equivariance:

- **Radial basis expansion:** 16 Gaussians, $\exp\!\left(-(r-\mu_k)^2 / 2\delta^2\right)$, with centers over $[0.7, 3.0]$.
- **Stable initialization:** scaled-down output layers (0.01 for $\phi_x$, 0.1 for $\phi_h$ and the energy head) and mean instead of sum aggregation.

Validation MAE then fell from 0.77 to 0.19 within 10 epochs on the same small dataset.

---

## The Optimizer

Hand-written Adam: batch size 64, learning rate $3\times10^{-4}$, 100 epochs, width 32, 3 layers. The loss is energy + force MSE (autodiff head) or force MSE alone (direct head).

---

## Results

### Equivariance (max absolute error, float64)

Random orthogonal matrices come from a sign-fixed QR decomposition ($\det = \pm1$). Tests use an asymmetric configuration, so symmetry can't hide errors.

| Test | Untrained Autodiff | Untrained Direct | Trained Autodiff | Trained Direct |
|------|--------------------|------------------|------------------|----------------|
| Rotation | 2.0e-18 | 1.8e-16 | 3.0e-14 | 3.7e-14 |
| Reflection | 2.0e-18 | 1.5e-16 | 1.1e-14 | 3.9e-14 |
| Translation | 3.9e-18 | 6.7e-16 | 2.7e-14 | 4.3e-14 |
| Permutation | 6.5e-19 | 0.0 | 5.3e-15 | 1.3e-14 |

All errors are rounding noise. Energy invariance under rotation and reflection is $\leq 5.3\times10^{-15}$.

### Force Accuracy

| Head | Train Loss | Val Force MAE (normalized) |
|------|------------|----------------------------|
| Autodiff | ~6e-4 | 0.017 |
| Direct | ~2e-4 | 0.0074 |

Losses differ in definition, so compare MAE. MAE is in units of the force standard deviation (3.78). On a fresh trajectory, the autodiff head's force RMSE is 0.081 (~2%).

### MD Energy Conservation (4,000 steps, $\Delta t = 0.005$)

| Energy Measured | Max $\lvert\Delta E\rvert$ | Drift Slope | Relative |
|-----------------|----------------------------|-------------|----------|
| True LJ dynamics | 3.5e-3 | −3.9e-6 | 8.8e-5 |
| Autodiff, own energy | 4.7e-3 | −4.9e-6 | 1.2e-4 |
| Autodiff, true LJ energy on its path | 5.3e-2 | +1.6e-5 | 1.3e-3 |
| Direct, true LJ energy on its path | 4.6e-2 | +6.4e-4 | 1.1e-3 |

- **The autodiff head conserves its own energy** about as well as true LJ.
- **The direct head is more accurate but worse dynamically:** about half the rollout force error, but ~40× the drift slope, since its forces need not be the gradient of any energy.
- **Both rollouts stay stable:** bounded cluster (max radius 1.1–1.23) and flat force error.

---

## Plots

![Training curves](figs/training.png)

*Training curves for both force heads.*

![Force parity](figs/parity.png)

*Predicted vs true forces.*

![Energy conservation](figs/energy.png)

*Energy conservation during MD rollout.*

![Rollout quality](figs/rollout_quality.png)

*Rollout quality of the learned force fields against true LJ.*

---

## Known Limitations

- The drift comparison is one 20-time-unit trajectory and one seed, with similar max deviations for both heads.
- Snapshots are shuffled across splits, so correlated frames make validation MAE somewhat optimistic.
- Fresh-trajectory tests reuse the same starting cluster and temperature, so they measure interpolation only.
- Chaotic divergence saturates quickly for both heads and doesn't separate them.
- One species, 13 atoms, fully connected, no cutoff.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays, autodiff, `jit`, `vmap`, `scan` | `jax` |
| Dataset caching | `numpy` |
| Visualization | `matplotlib` |

Everything else, including the LJ engine, EGNN, Adam and equivariance tests, is written from scratch.

---

## How to Run

```bash
pip install jax numpy matplotlib
python run.py                              # every stage in CONFIG["stages"]
python run.py train                        # just training
python run.py equivariance rollout plots
```

Settings live in `CONFIG` in `run.py`. The dataset is cached on disk, and float64 is enabled for the equivariance test. The equivariance table prints to the terminal.
