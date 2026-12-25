import jax
import jax.numpy as jnp
import jax.random as jrand

N = 24      # particles per system at training time
EPS = 0.2   # softening length
BOX0 = 1.0  # half-width of the square box when n == N

def sample_system(key, n=N):
    """Random positions and a neutral set of +1/-1 charges. n must be even."""
    assert n % 2 == 0, "n must be even"
    key_pos, key_q = jrand.split(key)
    box = BOX0 * jnp.sqrt(n / N)  # keeps particle density fixed as n changes

    pos = jrand.uniform(key_pos, shape=(n, 2), minval=-box, maxval=box)
    charges = jnp.concatenate([jnp.ones(n // 2), -jnp.ones(n // 2)])
    charges = jrand.permutation(key_q, charges)
    return pos, charges

def sample_velocities(key, n=N, scale=0.1):
    return scale * jrand.normal(key, shape=(n, 2))

def pair_displacements(pos):
    diff = pos[:, None, :] - pos[None, :, :]
    return diff, jnp.sum(diff**2, axis=-1)

def pair_forces(pos, charges):
    diff, d2 = pair_displacements(pos)
    qq = charges[:, None] * charges[None, :]
    inv = (d2 + EPS**2) ** (-1.5)
    return (qq * inv)[..., None] * diff 

def coulomb_accel(pos, charges):
    return jnp.sum(pair_forces(pos, charges), axis=1)

def coulomb_energy(pos, vel, charges):
    ke = 0.5 * jnp.sum(vel**2)
    _, d2 = pair_displacements(pos)
    qq = charges[:, None] * charges[None, :]
    pair_u = qq / jnp.sqrt(d2 + EPS**2)
    off_diag = ~jnp.eye(pos.shape[0], dtype=bool)
    pe = 0.5 * jnp.sum(jnp.where(off_diag, pair_u, 0.0))
    return ke + pe

def make_dataset(key, n_samples, n=N):
    keys = jrand.split(key, n_samples)
    pos, charges = jax.vmap(lambda k: sample_system(k, n=n))(keys)
    accel = jax.vmap(coulomb_accel)(pos, charges)
    return pos, charges, accel

def target_scale(accel):
    return jnp.std(accel)
  
