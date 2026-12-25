import os
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrand
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import (N, make_dataset, sample_system, sample_velocities,
                  pair_displacements, pair_forces, coulomb_accel, coulomb_energy)
from models import forward, MODEL_CONFIGS
from train import load_checkpoint, CKPT_DIR, HERE

FIG_DIR = os.path.join(HERE, "figures")

def predict(ckpt, cfg, pos, charges, batch_size=100):
    """Batched prediction in real units: (accel (S, n, 2), alpha (S, n, n))."""
    f = jax.jit(jax.vmap(lambda p, x, q: forward(p, x, q, cfg), in_axes=(None, 0, 0)))
    preds, alphas = [], []
    for i in range(0, len(pos), batch_size):
        pred, alpha = f(ckpt["params"], pos[i:i + batch_size], charges[i:i + batch_size])
        preds.append(pred)
        alphas.append(alpha)
    return jnp.concatenate(preds) * ckpt["scale"], jnp.concatenate(alphas)
  
def relative_error(pred, true):
    return float(jnp.sqrt(jnp.sum((pred - true) ** 2) / jnp.sum(true**2)))
  
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close(fig)
  
def error_vs_n(ckpts, n_values, key, n_test=500):
    results = {name: [] for name in ckpts}
    for n in n_values:
        key, sub = jrand.split(key)
        pos, q, acc = make_dataset(sub, n_test, n=n)
        for name, ckpt in ckpts.items():
            pred, _ = predict(ckpt, MODEL_CONFIGS[name], pos, q)
            results[name].append(relative_error(pred, acc))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, errs in results.items():
        ax.plot(n_values, errs, marker="o", label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Number of particles (n)")
    ax.set_ylabel("Relative acceleration error")
    ax.set_title("Generalization error vs. system size")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    save(fig, "error_vs_n.png")
    return results

def far_field_fraction(pos, charges, cutoff):
    forces = pair_forces(pos, charges)
    _, d2 = pair_displacements(pos)
    a_far = jnp.sum(jnp.where((d2 > cutoff**2)[..., None], forces, 0.0), axis=1)
    a_tot = jnp.sum(forces, axis=1)
    return jnp.linalg.norm(a_far, axis=-1) / (jnp.linalg.norm(a_tot, axis=-1) + 1e-12)

def error_vs_far_fraction(ckpts, key, cutoff, n_test=1000, n_bins=5):
    pos, q, acc = make_dataset(key, n_test, n=N)
    frac = np.asarray(
        jax.vmap(lambda x, c: far_field_fraction(x, c, cutoff))(pos, q)
    ).ravel()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    which = np.digitize(frac, edges[1:-1]) 

    acc_np = np.asarray(acc)
    acc_norm = np.linalg.norm(acc_np, axis=-1).ravel()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, ckpt in ckpts.items():
        pred, _ = predict(ckpt, MODEL_CONFIGS[name], pos, q)
        err = np.linalg.norm(np.asarray(pred) - acc_np, axis=-1).ravel() / (acc_norm + 1e-12)
        curve = [float(np.median(err[which == b])) if np.any(which == b) else np.nan
                 for b in range(n_bins)]
        ax.plot(centers, curve, marker="o", label=name)

    ax.set_xlabel("Far-field acceleration fraction")
    ax.set_ylabel("Median per-particle relative error")
    ax.set_title(f"Error vs. far-field fraction (cutoff={cutoff})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "error_vs_far_fraction.png")

def attention_analysis(ckpt, cfg, key, n_samples=200):
    pos, q, _ = make_dataset(key, n_samples, n=N)
    _, alpha = predict(ckpt, cfg, pos, q)
    _, d2 = jax.vmap(pair_displacements)(pos)
    qq = q[:, :, None] * q[:, None, :]
    offdiag = np.broadcast_to(~np.eye(pos.shape[1], dtype=bool), alpha.shape)

    r = np.sqrt(np.asarray(d2))[offdiag]
    a = np.asarray(alpha)[offdiag]
    qq_flat = np.asarray(qq)[offdiag]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    valid = (r > 0) & (a > 0)
    ax1.scatter(r[valid], a[valid], s=4, alpha=0.15, label="pairs")
    r_grid = np.geomspace(max(r[valid].min(), 1e-2), r[valid].max(), 100)
    ref = np.median(a[valid]) * np.median(r[valid]) ** 2
    ax1.plot(r_grid, ref / r_grid**2, "k--", lw=1.5, label=r"slope of $1/r^2$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Pair distance r")
    ax1.set_ylabel(r"Attention weight $\alpha_{ij}$")
    ax1.set_title("Attention vs. distance")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    ax2.bar(["like (qq > 0)", "opposite (qq < 0)"],
            [float(np.mean(a[qq_flat > 0])), float(np.mean(a[qq_flat < 0]))])
    ax2.set_ylabel(r"Mean $\alpha_{ij}$")
    ax2.set_title("Attention by charge sign")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Attention analysis: {cfg['mode']}")
    save(fig, f"attention_{cfg['mode']}.png")

def equivariance_error(ckpt, cfg, key, n_samples=100):
    pos, q, _ = make_dataset(key, n_samples, n=N)
    theta = jrand.uniform(key, (), minval=0.0, maxval=2.0 * jnp.pi)
    c, s = jnp.cos(theta), jnp.sin(theta)
    R = jnp.array([[c, -s], [s, c]])
    out, _ = predict(ckpt, cfg, pos, q)
    out_rot, _ = predict(ckpt, cfg, pos @ R.T, q)
    return relative_error(out_rot, out @ R.T)

def leapfrog_rollout(accel_fn, pos0, vel0, dt, n_steps):
    def body(carry, _):
        pos, vel = carry
        vel_half = vel + 0.5 * dt * accel_fn(pos)
        pos_new = pos + dt * vel_half
        vel_new = vel_half + 0.5 * dt * accel_fn(pos_new)
        return (pos_new, vel_new), (pos_new, vel_new)

    _, traj = jax.lax.scan(body, (pos0, vel0), None, length=n_steps)
    return traj

def rms_error(traj, ref):
    d = np.asarray(traj, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    return np.sqrt(np.mean(np.sum(d**2, axis=-1), axis=-1))

def rollout_comparison(ckpts, key, dt=0.01, n_steps=300):
    k1, k2, k_noise = jrand.split(key, 3)
    pos0, charges = sample_system(k1)
    vel0 = sample_velocities(k2)
    energy = jax.vmap(coulomb_energy, in_axes=(0, 0, None))

    def drift(traj_pos, traj_vel):
        e = np.asarray(energy(traj_pos, traj_vel, charges))
        return np.abs(e - e[0]) / (np.abs(e[0]) + 1e-12)

    true_fn = lambda pos: coulomb_accel(pos, charges)
    true_pos, true_vel = leapfrog_rollout(true_fn, pos0, vel0, dt, n_steps)
    noisy0 = pos0 + 1e-4 * jrand.normal(k_noise, pos0.shape)
    noisy_pos, _ = leapfrog_rollout(true_fn, noisy0, vel0, dt, n_steps)

    t = np.arange(1, n_steps + 1) * dt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.semilogy(t, rms_error(noisy_pos, true_pos), "k--", label="true + 1e-4 noise")
    ax2.semilogy(t, drift(true_pos, true_vel), "k--", label="true sim")

    for name, ckpt in ckpts.items():
        cfg = MODEL_CONFIGS[name]
        model_fn = lambda pos: forward(ckpt["params"], pos, charges, cfg)[0] * ckpt["scale"]
        m_pos, m_vel = leapfrog_rollout(model_fn, pos0, vel0, dt, n_steps)
        if not bool(jnp.all(jnp.abs(m_pos) < 1e6)):
            print(f"note: the {name} rollout diverged")
        ax1.semilogy(t, rms_error(m_pos, true_pos), label=name)
        ax2.semilogy(t, drift(m_pos, m_vel), label=name)

    ax1.set_ylabel("RMS position error")
    ax1.set_title("Rollout trajectory error")
    ax2.set_ylabel("Relative energy drift")
    ax2.set_title("Energy conservation under rollout")
    for ax in (ax1, ax2):
        ax.set_xlabel("Time")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    save(fig, "rollout_comparison.png")

def main():
    missing = [n for n in MODEL_CONFIGS
               if not os.path.exists(os.path.join(CKPT_DIR, f"{n}.pkl"))]
    if missing:
        raise SystemExit(f"Missing checkpoints for {missing}. Run `python train.py` first.")

    os.makedirs(FIG_DIR, exist_ok=True)
    ckpts = {n: load_checkpoint(os.path.join(CKPT_DIR, f"{n}.pkl")) for n in MODEL_CONFIGS}
    k1, k2, k3, k4, k5 = jrand.split(jrand.PRNGKey(123), 5)

    n_values = [24, 32, 48, 64]
    results = error_vs_n(ckpts, n_values, k1)
    error_vs_far_fraction(ckpts, k2, MODEL_CONFIGS["cutoff"]["cutoff"])

    gat_names = ["gat_softmax", "gat_sigmoid", "gat_softmax_gain"]
    for name, subk in zip(gat_names, jrand.split(k3, len(gat_names))):
        attention_analysis(ckpts[name], MODEL_CONFIGS[name], subk)

    lines = [f"relative error at n = {n_values}"]
    lines += [f"{name:18s}" + "  ".join(f"{e:.4f}" for e in errs)
              for name, errs in results.items()]
    lines.append("")
    lines += [f"{name:18s}equivariance error {equivariance_error(c, MODEL_CONFIGS[name], k4):.2e}"
              for name, c in ckpts.items()]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(FIG_DIR, "results.txt"), "w") as f:
        f.write(report + "\n")

    rollout_comparison(ckpts, k5)
  
if __name__ == "__main__":
    main()
  
