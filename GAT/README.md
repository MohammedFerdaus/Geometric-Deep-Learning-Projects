# Project 07 — Attention-Augmented GNN (Long-Range Coulomb Interactions)

Part of the **GDL Foundations** series — a structured sequence of geometric deep learning projects built entirely from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. **GNN + Transformer — Long-Range Interaction Model** ← you are here

---

## The Problem

Charged particles in two dimensions interact through a softened Coulomb force (units $k = m = 1$, softening $\epsilon = 0.2$):

$$a_i = \sum_{j \neq i} q_i q_j \frac{x_i - x_j}{\left(\lVert x_i - x_j\rVert^2 + \epsilon^2\right)^{3/2}}, \qquad U = \sum_{i \lt j} \frac{q_i q_j}{\sqrt{\lVert x_i - x_j\rVert^2 + \epsilon^2}}$$

Given positions and charges, the network predicts every particle's acceleration. The interaction is long-ranged, so a graph network that only connects nearby particles is missing part of the answer. This project asks:

1. How much does a distance cutoff cost?
2. Does attention-weighted message passing beat a plain sum over all pairs?
3. Does softmax attention, whose weights always sum to 1, carry over to systems larger than the training size?

Each system has 24 particles (12 positive, 12 negative) placed uniformly in $[-1, 1]^2$. Data is generated on the fly from fixed seeds: 50,000 training and 5,000 validation systems, with targets divided by the training-set standard deviation.

---

## Repository Structure

```
gat_coulomb/
├── data.py        — sampling, softened-Coulomb forces and energy, dataset build
├── models.py      — MLPs, the five aggregation modes, message passing, equivariant readout
├── train.py       — loss, training loop, checkpoints for all five models
├── eval.py        — size generalization, far-field error, attention, equivariance, leapfrog rollout
├── checkpoints/   — trained parameters, one .pkl per model
└── figures/       — plots and results.txt
```

---

## Method 1 — Message Passing

Each particle starts with features $h_i = \phi_0(q_i)$. Every layer works on pairs:

$$m_{ij} = \phi_m\!\left(h_i, h_j, d_{ij}^2\right), \qquad s_{ij} = \phi_s\!\left(h_i, h_j, d_{ij}^2\right)$$

$$h_i' = h_i + \phi_h\!\left(h_i,\; \sum_j \alpha_{ij}\, m_{ij}\right)$$

The acceleration is read out as a weighted sum of relative position vectors:

$$a_i = \sum_j \alpha_{ij}\, \phi_w\!\left(h_i, h_j, d_{ij}^2\right) (x_i - x_j)$$

All $\phi$ are ReLU MLPs (width 64), with 3 message-passing layers.

### Why It Is Equivariant

The networks only see charges and squared distances, which do not change under rotation or reflection. Positions enter the output only as $(x_i - x_j)$ times a scalar. Rotating the input therefore rotates the output, translating it changes nothing, and relabeling particles relabels the accelerations.

---

## Method 2 — The Five Aggregations

The models differ only in how $\alpha_{ij}$ is defined. $\sigma$ is the sigmoid and $C = 23$ is a fixed constant.

| Model | Graph | $\alpha_{ij}$ |
|---|---|---|
| `cutoff` | pairs with $d \lt 0.5$ | $1/C$ |
| `full` | all pairs | $1/C$ |
| `gat_softmax` | all pairs | $`\mathrm{softmax}_j(s_{ij})`$ |
| `gat_sigmoid` | all pairs | $$\sigma(s_{ij})/C$$ |
| `gat_softmax_gain` | all pairs | $`\mathrm{softmax}_j(s_{ij}) \cdot \sum_k \sigma(s_{ik}) / C`$ |

The softmax weights always sum to 1, but Coulomb forces add up, so their total should be free to grow. `gat_softmax_gain` restores a data-dependent total without adding parameters.

### A Note on Initialization

Two problems had to be fixed before the comparison meant anything.

- **Unscaled sums diverged.** Summing 23 messages per layer gave losses up to about $10^8$. Dividing by $C$, clipping gradients and shrinking the readout's final layer fixed this.
- **Attention gates failed to train.** `gat_sigmoid` stalled at a validation MSE of 0.060 with every gate stuck fully open, which made it behave like `full`. `gat_softmax_gain` stopped learning altogether. Scaling the final layer of every score network by 0.01 at initialization fixed both, and `gat_sigmoid` reached $1.9\times10^{-5}$.

---

## The Optimizer

Adam from `optax` with a cosine learning-rate decay from $10^{-3}$ to zero, gradient clipping at global norm 1.0, batch size 128 and 100 epochs. The loss is the mean squared error on the scaled accelerations. All five models use the same seed, so they share the data and batch order.

---

## Results

### Accuracy and size generalization

Models are trained at $n = 24$ only. For larger $n$ the box grows with $\sqrt{n/24}$, so particle density stays fixed. Values are relative acceleration error on 500 new systems.

| Model | n = 24 | n = 32 | n = 48 | n = 64 |
|---|---|---|---|---|
| `cutoff` | 0.338 | 0.355 | 0.373 | 0.390 |
| `full` | 0.244 | 2.03 | 96.7 | 1079 |
| `gat_softmax` | 0.0069 | 0.260 | 0.511 | 0.629 |
| `gat_sigmoid` | **0.0043** | **0.047** | 0.146 | 0.277 |
| `gat_softmax_gain` | 0.0060 | 0.049 | **0.138** | **0.226** |

![Error vs system size](figs/error_vs_n.png)

### Long-range contributions

Particles are binned by the fraction of their acceleration that comes from partners beyond the cutoff (the last bin includes all values above 0.8). The median error of `cutoff` rises from 0.17 to 0.99. `full` rises from 0.17 to 0.40. The three attention models stay near zero and overlap in the plot.

![Error vs far-field fraction](figs/error_vs_far_fraction.png)

### What the attention learns

Readout attention falls with distance in all three models and flattens at short range. `gat_sigmoid` is close to a single curve in distance. `gat_softmax` forms a wide band, since each weight depends on all the other particles through the normalization, and `gat_softmax_gain` is in between. Charge sign has little effect on the mean weight. The dashed line shows the slope of $1/r^2$ only.

| Sigmoid | Softmax | Softmax with gain |
|---|---|---|
| ![](figs/attention_sigmoid.png) | ![](figs/attention_softmax.png) | ![](figs/attention_softmax_gain.png) |

### Leapfrog rollout

Each model replaces the true force in a leapfrog integrator ($\Delta t = 0.01$, 300 steps).

![Rollout comparison](figs/rollout_comparison.png)

`gat_sigmoid` and `gat_softmax_gain` follow the true trajectory about as closely as a copy of the true simulator started $10^{-4}$ away. `gat_softmax` tracks it early on, then diverges at about $t = 2.4$. `gat_sigmoid` has the lowest energy drift of the learned models.

### Equivariance

| Model | Rotation error (float32) |
|---|---|
| `cutoff` | 5.9e-7 |
| `full` | 2.3e-6 |
| `gat_softmax` | 3.8e-7 |
| `gat_sigmoid` | 5.4e-7 |
| `gat_softmax_gain` | 4.6e-7 |

### Findings

1. **Attention matters at the training size.** The attention models are about 35 to 57 times more accurate than the plain sum over all pairs.
2. **Softmax transfers poorly to larger systems.** It is very accurate at $n = 24$ but worse than `cutoff` from $n = 48$.
3. **Letting the total weight vary helps.** At $n = 64$, `gat_softmax_gain` has about 2.8 times lower error than `gat_softmax`, and `gat_sigmoid` is close behind it.
4. **Size transfer is not solved.** The attention models' errors still grow by roughly 40 to 90 times from $n = 24$ to 64, while `cutoff` stays nearly flat.

### Limitations

- One training seed, so small gaps such as `gat_sigmoid` versus `gat_softmax_gain` are not meaningful.
- The rollout uses a single initial condition.
- The cutoff radius (0.5) was not tuned.
- Only rotation equivariance is tested numerically. The other symmetries follow from the architecture.
- Why `full` does so much worse than the attention models was not isolated. One possibility is that the exponential or sigmoid in the score makes the sharp short-range kernel easier to represent.

---

## Libraries

| Purpose | Library |
|---|---|
| Arrays, autodiff, `jit`, `vmap`, `scan` | jax |
| Optimizer | optax |
| Binning and plot data | numpy |
| Visualization | matplotlib |

The physics engine, the MLPs, all five aggregation modes, the message passing, the equivariant readout, the integrator and the evaluation are written from scratch. No graph-learning or equivariance library is used.

---

## How to Run

```
pip install jax optax numpy matplotlib
python train.py      # trains all five models into checkpoints/
python eval.py       # writes figures/ from the checkpoints
```

A GPU is strongly recommended for training (`pip install "jax[cuda12]"`; Colab has it preinstalled). To skip training, keep the provided `checkpoints/` folder and run `eval.py` alone. The checkpoints are pickle files, so only load ones you trust.
