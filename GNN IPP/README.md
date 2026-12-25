# Project 03 — GNN Interatomic Property Predictor

Part of the GDL Foundations series: geometric deep learning projects built from scratch in Python using only NumPy and JAX.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor ← you are here
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. GNN + Equivariance — Machine-Learned Interatomic Potential
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

A molecule is naturally a graph: atoms are nodes, and atom pairs within a distance cutoff are edges. A message-passing neural network (MPNN) predicts QM9 atomization energy from atomic positions and types alone, with no bond information.

The key requirement is permutation invariance: relabeling atoms must not change the prediction. The architecture guarantees this by construction, and it is also verified directly.

---

## Repository Structure

```
GNN IPP/
├── data/
│   ├── load_qm9.py      — QM9 download/parsing, target selection, splitting
│   └── graph_utils.py   — cutoff edges, one-hot atom types, molecule → graph
├── model/
│   ├── init.py          — Glorot initialization for every MLP
│   ├── layers.py        — vectorized message / aggregate / update
│   └── mpnn.py          — embed → message passing → pool → readout
├── train.py             — loss, Adam training loop, checkpointing/resume
├── plot_results.py      — load a checkpoint and produce all plots
├── visualize.py         — loss, parity, histogram and error-vs-size plots
└── figs/                — output plots
```

---

## Method 1 — Graph Construction

Nodes are one-hot encoded over H, C, N, O and F. Edges come from an $O(N^2)$ pairwise cutoff (default 5.0 Å), with the Euclidean distance as the only edge feature. This is cheap for QM9 (≤29 atoms), though most molecules end up nearly fully connected.

---

## Method 2 — Message Passing Network

### Layer Updates

For each of $T = 3$ layers:

```math
m_{ij}^{(t)} = \phi_m\left(h_i^{(t-1)}, h_j^{(t-1)}, e_{ij}\right), \qquad M_i^{(t)} = \sum_{j \in \mathcal{N}(i)} m_{ij}^{(t)}, \qquad h_i^{(t)} = \phi_u\left(h_i^{(t-1)}, M_i^{(t)}\right)
```

$\phi_m$ and $\phi_u$ are two-layer ReLU MLPs with `hidden_dim=64`, after an embedding of the 5-dimensional one-hot input. Final node states are mean-pooled and passed to a readout MLP.

### Permutation Invariance

The same MLPs act on every node and edge, and both aggregation (sum) and pooling (mean) are order-independent, so atom numbering cannot affect the output.

### Pooling and Target Choice

- **Sum pooling on raw internal energy (U0, index 7)** underfit badly, with normalized train loss stuck near 0.33.
- **Mean pooling** fixed exploding initial activations, but hides the atom count that raw U0 depends on.
- **Atomization energy (index 12)** removes the large per-atom reference energies and resolved the underfitting.

---

## The Optimizer

Adam (`optax`) on standardized targets, using training-split statistics only. Metrics are reported in eV. Training checkpoints every 3 epochs and is resumable.

---

## Results

| Run | Target / Pooling | Molecules | Epochs | Train Loss (norm.) | Test MAE | Test Max Error | Baseline MAE |
|-----|------------------|-----------|--------|--------------------|----------|----------------|--------------|
| Smoke test | U0, sum | 200 | 40 | 0.33 | 572 eV | 2028 eV | ~800 eV |
| Main run | Atomization, mean | 1000 | 50 | 0.0219 | 1.33 eV | 6.86 eV | ~7.5 eV |

The baseline predicts the training mean. Main-run target std is 9.4 eV.

- **Systematic bias:** mean error is -1.1 eV (std 1.3 eV), over-predicting the magnitude of atomization energy.
- **No size trend:** absolute error does not grow from 10 to 25 atoms, and the largest error is on one of the smallest molecules.

---

## Plots

![Training loss curve](figs/ae_1000_loss.png)

*Training loss over 50 epochs.*

![Predicted vs true atomization energy](figs/ae_1000_parity.png)

*Parity plot: predicted vs true atomization energy on the test set.*

![Histogram of test errors](figs/ae_1000_hist.png)

*Test error distribution, showing the offset from zero.*

![Absolute error vs number of atoms](figs/ae_1000_error_vs_size.png)

*Absolute error vs molecule size.*

---

## Known Limitations

- **No batching or JIT.** Graphs vary in size and are processed one at a time, so the main run took ~5 hours on CPU. Disjoint-union batching would fix this.
- **No crystal extension.** Materials Project data with periodic boundaries was not worth the added cost at this stage.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Arrays / autodiff | `jax`, `jax.numpy` |
| Optimizer | `optax` |
| Dataset IO only | `torch_geometric.datasets.QM9` (no GNN layers used) |
| Visualization | `matplotlib` |

Message passing, the MPNN, initialization and the training loop are implemented from scratch.

---

## How to Run

```bash
python -m train                  # full training run, resumable
python -m plot_results ae_1000   # load latest checkpoint, produce all plots
```
