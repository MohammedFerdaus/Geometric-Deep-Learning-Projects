# Geometric Deep Learning Projects

Seven geometric deep learning projects applied to physics and chemistry problems, built in Python with NumPy and JAX. Models and physics engines are written from scratch, with `optax` (optimization) and PyTorch Geometric (dataset loading) borrowed where noted in each project.

| # | Project | Problem | Architecture |
|---|---------|---------|--------------|
| 1 | Heat Equation Surrogate | 2D diffusion | CNN |
| 2 | Reduced-Order Dynamics | 0D tokamak energy balance | LSTM |
| 3 | Interatomic Property Predictor | QM9 atomization energy | Message-passing GNN |
| 4 | Equivariant Force Field | 13-atom Lennard-Jones cluster | E(3)-equivariant GNN |
| 5 | Interatomic Potential for MD | MD17 ethanol | PaiNN-style equivariant GNN |
| 6 | Spatiotemporal PDE Surrogate | 1D Navier–Stokes | ConvLSTM vs CNN |
| 7 | Long-Range Interactions | 2D Coulomb particles | Attention-augmented GNN |

---

## 01 — Heat Equation Surrogate

**About:** replace an 8-step finite-difference rollout with one network pass. An explicit solver generates the data from random Gaussian temperature bumps, and a from-scratch autodiff engine handles training.

**Architecture:** 4-layer CNN (8 channels, 5×5 kernels) trained with SGD. A single linear convolution serves as a correctness check, since one solver timestep is itself a 3×3 convolution.

- **Good:** the deep CNN visually matched the solver (val loss 2.3e-4), and all 30 gradient checks passed.
- **Limits:** the single-layer kernel matched the true stencil only qualitatively, since smooth data doesn't pin it down.

---

## 02 — Reduced-Order Plasma Dynamics

**About:** predict density and temperature of a simplified tokamak model under time-varying heating, with RK4 as ground truth. Confinement time depends on the state itself, which creates nonlinear feedback.

**Architecture:** LSTM with explicit gates and a linear output layer, trained on one-step targets and then rolled out autoregressively.

- **Good:** one-step loss reached $10^{-6}$ with no overfitting gap.
- **Bad:** rollout error grew exponentially before saturating, with predictions drifting along the wrong trend.
- **Lesson:** a strong single-trajectory link between stiffness and error was mostly a time confound, and pooling trajectories weakened it.

---

## 03 — Interatomic Property Predictor

**About:** predict QM9 molecular atomization energy from atom types and positions, with no bond information. Predictions must not depend on how atoms are numbered.

**Architecture:** 3-layer message-passing GNN over distance-cutoff graphs, with summed messages, mean pooling and an MLP readout.

- **Good:** 1.33 eV test MAE vs ~7.5 eV for predicting the mean, using 1,000 molecules.
- **Bad:** a systematic -1.1 eV bias, and unbatched training took ~5 hours on CPU.
- **Lesson:** sum pooling on raw internal energy underfit badly. Mean pooling with an atomization energy target fixed it.

---

## 04 — Rotation-Equivariant Force Field

**About:** learn forces for a 13-atom Lennard-Jones cluster that respect rotation, reflection, translation and permutation symmetry, then test them in molecular dynamics.

**Architecture:** EGNN with radial basis distance features and two force heads: energy gradient (autodiff) and direct coordinate update.

- **Good:** symmetries held to rounding error, even before training.
- **Tradeoff:** the direct head predicted forces more accurately, but its energy drifted ~40× faster in MD.
- **Lesson:** feeding in raw squared distance stalled training. Radial basis features and gentler initialization fixed it.

---

## 05 — Machine-Learned Interatomic Potential

**About:** learn ethanol's energy surface from 1,000 MD17 frames and run molecular dynamics using only the learned potential.

**Architecture:** PaiNN-style network with scalar and vector features over three message and update rounds, with forces from the energy gradient.

- **Good:** 0.661 kcal/mol/Å force MAE, stable 10 ps dynamics and $\Delta t^2$ energy scaling.
- **Limits:** one molecule and one trajectory, with a slow upward energy wander that wasn't fully explained.

---

## 06 — Navier–Stokes Surrogate

**About:** test whether recurrent memory helps a learned fluid simulator. A finite-volume solver generates 1D compressible flow, and each model rolls out for ~300 steps.

**Architecture:** ConvLSTM vs a memoryless CNN with a similar parameter count (~36–37k), both predicting the change between frames.

- **Good:** the CNN stayed stable over long rollouts (2.5% error).
- **Bad:** the ConvLSTM was better at medium horizons, then developed grid-scale oscillations and negative densities.
- **Open question:** resetting the hidden state barely helped, so the cause of the instability is still unknown.

---

## 07 — Long-Range Coulomb Interactions

**About:** predict accelerations of 24 charged particles, measure what distance cutoffs cost and check whether attention transfers to up to 64 particles.

**Architecture:** equivariant message passing with five aggregation modes (cutoff, full sum, softmax, sigmoid, softmax with gain).

- **Good:** attention was ~35–57× more accurate than a plain sum at the training size.
- **Bad:** size transfer is unsolved. Softmax fell behind the cutoff model at 48 particles.
- **Lesson:** softmax weights always sum to 1, while forces add up. Letting the total weight vary transferred better.

---

## Key Takeaways

1. **One-step accuracy doesn't guarantee rollout stability.** Projects 2 and 6 had low one-step error but diverging rollouts.
2. **Build symmetries into the architecture.** Projects 4 and 5 got them exactly, without having to learn them.
3. **Physical structure matters as much as accuracy.** Energy-gradient forces conserved energy better than more accurate direct forces.
4. **Small design choices decide outcomes.** Pooling, targets, initialization and distance features turned failing models into working ones.
5. **Memory and attention aren't automatic wins.** Their value depended on the horizon and system size tested.
6. **Generalization is the open problem.** Most results test interpolation on one seed or a narrow data distribution.
