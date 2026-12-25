# Project 05 — GNN + E(3)-Equivariance (Machine-Learned Interatomic Potential for MD)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python with JAX. Only Adam (`optax`) and dataset download/reading (PyTorch Geometric) are borrowed.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential ← you are here
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

Molecular dynamics (MD) needs atomic forces at every step, and quantum-mechanical forces are expensive. A machine-learned interatomic potential (MLIP) learns the energy surface instead. This project trains an equivariant network on MD17 ethanol and runs MD with only the learned potential.

The network predicts an invariant energy, and forces are its negative gradient, as in NequIP, MACE and Allegro. Forces are therefore conservative and equivariant by construction:

```math
F_i = -\frac{\partial E_\theta}{\partial x_i}, \qquad E(Rx + t) = E(x), \qquad F(Rx + t) = R\,F(x), \qquad F(\pi x) = \pi F(x)
```

---

## Repository Structure

```
mlip/
├── config.py             — hyperparameters and MD constants (kcal/mol, Å, amu, fs)
├── data.py               — MD17 loading, splits, shared-scale normalization, batching
├── radial.py             — pair geometry, cosine cutoff, radial basis
├── painn.py              — initialization, message/update blocks, energy, forces
├── train.py              — force-matching loss, Adam, evaluation, checkpoint/resume
├── equivariance_test.py  — rotation/reflection/translation/permutation tests
├── md.py                 — velocity Verlet, kinetic energy, temperature, drift stats
├── analysis.py           — training, parity, energy, dt sweep and bond plots
├── run.py                — stages, switches, blow-up checks, safety gate
└── figs/                 — output plots
```

---

## Method 1 — Data

Ethanol has 9 atoms, and MD17 trajectories were generated at 500 K. Frames are drawn at random over the whole trajectory (1,000 train / 200 val / 1,000 test), since consecutive frames are nearly identical.

Energies and forces share one scale, the training force standard deviation $\sigma_F = 26.195$ kcal/mol/Å, which keeps $F = -\partial E/\partial x$ consistent:

```math
\hat E = \frac{E - \bar E}{\sigma_F}, \qquad \hat F = \frac{F}{\sigma_F}
```

The mean is subtracted in float64 before casting to float32, since raw energies are ~$10^5$ kcal/mol.

---

## Method 2 — PaiNN-Style Network

### Features

Each atom carries invariant scalars $s_i \in \mathbb{R}^F$ (initialized from atomic number) and equivariant vectors $v_i \in \mathbb{R}^{F\times 3}$ (initialized to zero) on a dense, masked, fully connected graph. Distances use $\mathrm{rbf}_n(d) = \sin(n\pi d/r_c)/d$, $n = 1..20$, with cutoff $f_c(d) = \tfrac12[\cos(\pi d/r_c) + 1]$ and $r_c = 5$ Å.

### Message and Update Blocks

```math
x_{ij} = \mathrm{MLP}_\phi(s_j)\odot W\,\mathrm{rbf}(d_{ij})\,f_c(d_{ij}), \qquad (a_{ij}, b_{ij}, c_{ij}) = \mathrm{split}(x_{ij})
```

```math
s_i \leftarrow s_i + \sum_{j\neq i} a_{ij}, \qquad v_i \leftarrow v_i + \sum_{j\neq i}\left( b_{ij}\odot v_j + c_{ij}\odot \hat r_{ij} \right)
```

```math
(a^{vv}, a^{sv}, a^{ss}) = \mathrm{MLP}\big([\,s_i,\ \lVert V v_i \rVert\,]\big), \qquad v_i \leftarrow v_i + a^{vv}\odot U v_i, \qquad s_i \leftarrow s_i + a^{ss} + a^{sv}\odot\langle U v_i, V v_i\rangle
```

After three rounds, $E = \sum_i \mathrm{MLP}_\text{out}(s_i)$.

### Why It Is Exactly Equivariant

MLPs see only invariants. Vectors are only scaled by invariants, mixed by bias-free maps $U, V$, or added to $\hat r_{ij}$. There are no cross products, so reflections are covered (E(3)). The summed energy is permutation invariant.

### Autodiff Details

- **SiLU activations:** training needs second derivatives, which ReLU zeroes.
- **Diagonal:** squared self-distance is set to 1.0 before the square root and masked afterward, avoiding NaN forces.

---

## The Optimizer

| Setting | Value |
|---------|-------|
| Channels / layers / radial basis | 64 / 3 / 20 |
| Optimizer | `optax` Adam, cosine decay $10^{-3} \to 0$, gradient clip 10 |
| Batch size / epochs | 16 / 200 |
| Loss (normalized) | $0.1\cdot\mathrm{MSE}(E) + \mathrm{MSE}(F)$ |
| Model selection | Best validation force MAE, checked every 10 epochs |
| Precision | float32 |

Checkpoints are written atomically every 5 epochs and resume if the config matches.

---

## Results

### Accuracy

| Metric | Test | Validation (best) |
|--------|------|-------------------|
| Force MAE (kcal/mol/Å) | 0.661 (~2.5% of $\sigma_F$) | 0.655 |
| Energy MAE (kcal/mol) | 0.150 | 0.139 |

Force parity is tight out to ±150 kcal/mol/Å. Energy scatter widens above about +5 kcal/mol, possibly from fewer training frames there (not checked).

### Equivariance

| Test | Untrained, float64 (max abs) | Trained, float32 (relative) |
|------|------------------------------|-----------------------------|
| Force rotation | 3.3e-14 | 1.9e-6 |
| Force reflection | 1.9e-14 | 1.7e-6 |
| Force translation | 1.2e-14 | 4.7e-6 |
| Force permutation | 3.5e-15 | 2.6e-7 |
| Energy rotation | 1.3e-15 | 3.7e-7 |
| Energy reflection | 4.4e-16 | 1.5e-7 |

All errors are rounding-level. The float64 test uses a random configuration, and the float32 test a real test frame.

### Molecular Dynamics (NVE)

Velocity Verlet, $\Delta t = 0.5$ fs, from a test frame with 300 K Maxwell-Boltzmann velocities and no center-of-mass drift.

| Run | Steps (Time) | Total-Energy Range (kcal/mol) | Slope (kcal/mol/ps) | Std |
|-----|--------------|-------------------------------|---------------------|-----|
| From rest | 100 (50 fs) | max dev. 5.7e-2 (0.6% of 9.3 exchanged) | — | — |
| 300 K | 2,000 (1 ps) | 0.20 | −3.5e-2 | 2.8e-2 |
| Long | 20,000 (10 ps) | 0.36 | +1.6e-2 | 6.1e-2 |

| $\Delta t$ (fs) | 0.1 | 0.25 | 0.5 | 1.0 |
|-----------------|-----|------|-----|-----|
| std($\Delta E_\text{total}$), kcal/mol | 9.9e-4 | 8.5e-3 | 2.9e-2 | 1.0e-1 |

### Findings

- **Stable dynamics from 1,000 frames:** the molecule stays intact for 10 ps (pair distances 0.89–4.38 Å). Potential energy spans [−10.3, 7.6] kcal/mol vs a training range of [−9.6, 14.3].
- **$\Delta t^2$ scaling:** the log-log slope is 2.00, as expected for velocity Verlet.
- **Slow upward energy wander:** about 0.1 kcal/mol over 10 ps, with a step near 3 ps. A shadow-Hamiltonian shift is plausible but not directly tested.
- **Hotter than its label:** temperature averages ~600 K (range ~200–1000 K) because the starting frame is already +4.8 kcal/mol above the dataset mean.
- **O–H bond distribution:** MD and test frames both center near 0.975 Å (0.89–1.07 Å), with MD slightly broader.

---

## Plots

![Training curves](figs/training.png)

*Training curves.*

![Parity plots](figs/parity.png)

*Energy and force parity on the test set.*

![Short-run energy conservation](figs/energy_short.png)

*Energy conservation, short run.*

![Long-run energy conservation](figs/energy_long.png)

*Energy conservation over 10 ps.*

![Timestep sweep](figs/dt_sweep.png)

*Energy fluctuation vs timestep.*

![O-H bond distribution](figs/bonds.png)

*O–H bond lengths: MD trajectory vs test frames.*

---

## Known Limitations

- One molecule, one 10 ps trajectory, one seed.
- Random splits from a single trajectory make test error an interpolation measure.
- No DFT reference dynamics or vibrational spectrum.
- The timestep fit has four points, with segment slopes of ~1.7–2.4.
- Autodiff head only, so no direct-head comparison as in Project 04.
- Training and MD use float32. Float64 equivariance was tested on the untrained network only.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays, autodiff, `jit`, `vmap`, `scan` | `jax` |
| Adam, schedule, gradient clipping | `optax` |
| Array handling | `numpy` |
| Reading MD17 only | `torch`, `torch_geometric` |
| Visualization | `matplotlib` |

---

## How to Run

```bash
pip install jax optax numpy matplotlib torch torch_geometric
python run.py
```

Hyperparameters are in `config.py`, and switches are at the top of `run.py`:

| Switch | Meaning |
|--------|---------|
| `TRAIN` | Train (or resume), else load `params.pkl` and `meta.pkl` |
| `DO_MD` | Run the MD stages |
| `DO_DT_SWEEP` | Run the timestep sweep (slow) |
| `DO_BONDS` | Compare O–H bond distributions |
| `FORCE_LONG_RUN` | Run 10 ps even if earlier checks fail |

Each MD stage is checked for blow-ups, and failed short checks skip the long run. Outputs include the plots in `figs/`, `params.pkl`, `meta.pkl`, `checkpoint.pkl`, `traj_short.npz` and `traj.npz`.
