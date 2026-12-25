# Project 07 — Attention-Augmented GNN (Long-Range Coulomb Interactions)

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model ← you are here

---

## The Problem

Charged particles in 2D interact through a softened Coulomb force ($k = m = 1$, $\epsilon = 0.2$):

```math
a_i = \sum_{j \neq i} q_i q_j \frac{x_i - x_j}{\left(\lVert x_i - x_j\rVert^2 + \epsilon^2\right)^{3/2}}, \qquad U = \sum_{i \lt j} \frac{q_i q_j}{\sqrt{\lVert x_i - x_j\rVert^2 + \epsilon^2}}
```

A network predicts every acceleration from positions and charges. The force is long-ranged, so this project asks:

1. How much does a distance cutoff cost?
2. Does attention-weighted message passing beat a plain sum over all pairs?
3. Does softmax attention, whose weights sum to 1, transfer to larger systems?

Each system has 24 particles (12 positive, 12 negative) uniform in $[-1, 1]^2$, with 50,000 training and 5,000 validation systems generated from fixed seeds. Targets are divided by the training-set standard deviation.

---

## Repository Structure

```
gat_coulomb/
├── data.py     — sampling, Coulomb forces and energy, dataset build
├── models.py   — MLPs, five aggregation modes, message passing, equivariant readout
├── train.py    — loss and training loop for all five models
├── eval.py     — size transfer, far-field error, attention, equivariance, leapfrog rollout
└── figs/    — plots
```

---

## Method 1 — Message Passing

Particles start with $h_i = \phi_0(q_i)$. All $\phi$ are ReLU MLPs (width 64), with 3 layers:

```math
m_{ij} = \phi_m\!\left(h_i, h_j, d_{ij}^2\right), \qquad s_{ij} = \phi_s\!\left(h_i, h_j, d_{ij}^2\right), \qquad h_i' = h_i + \phi_h\!\left(h_i, \sum_j \alpha_{ij}\, m_{ij}\right)
```

```math
a_i = \sum_j \alpha_{ij}\, \phi_w\!\left(h_i, h_j, d_{ij}^2\right) (x_i - x_j)
```

**Equivariance:** the networks see only charges and squared distances, and positions enter the output only as $(x_i - x_j)$ times a scalar.

---

## Method 2 — The Five Aggregations

The models differ only in $\alpha_{ij}$, where $\sigma$ is the sigmoid and $C = 23$.

| Model | Graph | $\alpha_{ij}$ |
|-------|-------|---------------|
| `cutoff` | pairs with $d \lt 0.5$ | $1/C$ |
| `full` | all pairs | $1/C$ |
| `gat_softmax` | all pairs | $`\mathrm{softmax}_j(s_{ij})`$ |
| `gat_sigmoid` | all pairs | $`\sigma(s_{ij})/C`$ |
| `gat_softmax_gain` | all pairs | $`\mathrm{softmax}_j(s_{ij}) \cdot \sum_k \sigma(s_{ik}) / C`$ |

Softmax weights always sum to 1, but Coulomb forces add up. `gat_softmax_gain` restores a data-dependent total without adding parameters.

### Initialization Fixes

- **Unscaled sums diverged** (losses up to roughly $$10^8$$). Fixed by dividing by $C$, clipping gradients and shrinking the readout's final layer.
- **Attention gates failed to train.** `gat_sigmoid` stalled at 0.060 validation MSE with gates stuck open, and `gat_softmax_gain` stopped learning. Scaling each score network's final layer by 0.01 fixed both (`gat_sigmoid` reached $$1.9\times10^{-5}$$).

---

## The Optimizer

`optax` Adam with cosine decay from $10^{-3}$ to 0, gradient clipping at norm 1.0, batch size 128, 100 epochs, MSE on scaled accelerations. All models share one seed, data and batch order.

---

## Results

### Accuracy and Size Transfer

Trained at $n = 24$ only. Larger boxes scale with $\sqrt{n/24}$ to keep density fixed. Values are relative acceleration error on 500 new systems.

| Model | n = 24 | n = 32 | n = 48 | n = 64 |
|-------|--------|--------|--------|--------|
| `cutoff` | 0.338 | 0.355 | 0.373 | 0.390 |
| `full` | 0.244 | 2.03 | 96.7 | 1079 |
| `gat_softmax` | 0.0069 | 0.260 | 0.511 | 0.629 |
| `gat_sigmoid` | **0.0043** | **0.047** | 0.146 | 0.277 |
| `gat_softmax_gain` | 0.0060 | 0.049 | **0.138** | **0.226** |

### Equivariance (float32)

| Model | `cutoff` | `full` | `gat_softmax` | `gat_sigmoid` | `gat_softmax_gain` |
|-------|----------|--------|---------------|---------------|--------------------|
| Rotation error | 5.9e-7 | 2.3e-6 | 3.8e-7 | 5.4e-7 | 4.6e-7 |

### Findings

- **Attention matters at the training size:** attention models are ~35–57× more accurate than `full`.
- **Softmax transfers poorly:** it is worse than `cutoff` from $n = 48$.
- **A free total weight helps:** at $n = 64$, `gat_softmax_gain` has ~2.8× lower error than `gat_softmax`, with `gat_sigmoid` close behind.
- **Size transfer is unsolved:** attention errors grow ~40–90× from $n = 24$ to 64, while `cutoff` stays nearly flat.

---

## Plots

![Error vs system size](figs/error_vs_n.png)

*Error vs system size.*

![Error vs far-field fraction](figs/error_vs_far_fraction.png)

Error vs the fraction of acceleration from beyond the cutoff (last bin includes all above 0.8). Median `cutoff` error rises from 0.17 to 0.99 and `full` from 0.17 to 0.40, while attention models stay near zero.

| Sigmoid | Softmax | Softmax with Gain |
|---------|---------|-------------------|
| ![Sigmoid attention](figs/attention_sigmoid.png) | ![Softmax attention](figs/attention_softmax.png) | ![Softmax-with-gain attention](figs/attention_softmax_gain.png) |

Readout attention falls with distance and flattens at short range. Sigmoid is close to a single curve, softmax forms a wide band because of normalization, and gain sits between. Charge sign has little effect. The dashed line shows the slope of $1/r^2$ only.

![Rollout comparison](figs/rollout_comparison.png)

Leapfrog rollout ($\Delta t = 0.01$, 300 steps). `gat_sigmoid` and `gat_softmax_gain` track the truth about as well as a true simulator started $10^{-4}$ away, and `gat_softmax` diverges around $t = 2.4$. `gat_sigmoid` has the lowest energy drift of the learned models.

---

## Known Limitations

- One training seed, so small gaps (`gat_sigmoid` vs `gat_softmax_gain`) are not meaningful.
- The rollout uses a single initial condition.
- The 0.5 cutoff radius was not tuned.
- Only rotation equivariance is tested numerically.
- Why `full` does so much worse was not isolated. The sigmoid or exponential in the scores may represent the sharp short-range kernel more easily.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays, autodiff, `jit`, `vmap`, `scan` | `jax` |
| Optimizer | `optax` |
| Binning and plot data | `numpy` |
| Visualization | `matplotlib` |

The physics engine, models, integrator and evaluation are written from scratch, with no graph-learning or equivariance library.

---

## How to Run

```bash
pip install jax optax numpy matplotlib
python train.py   # train all five models
python eval.py    # write figures/
```
