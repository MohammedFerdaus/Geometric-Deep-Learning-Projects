import os
import pickle as pkl
import jax
import jax.numpy as jnp
import jax.random as jrand
import optax
from data import make_dataset, target_scale
from models import init_model, forward, MODEL_CONFIGS

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")

HIDDEN, N_LAYERS = 64, 3
N_TRAIN, N_VAL = 50_000, 5_000
EPOCHS, BATCH, LR = 100, 128, 1e-3

def loss_fn(params, pos, charges, target, cfg):
    f = lambda p, x, q: forward(p, x, q, cfg)
    pred, _ = jax.vmap(f, in_axes=(None, 0, 0))(params, pos, charges)
    return jnp.mean((pred - target) ** 2)

def make_train_step(opt, cfg):
    @jax.jit
    def step(params, opt_state, pos, charges, target):
        loss, grads = jax.value_and_grad(loss_fn)(params, pos, charges, target, cfg)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    return step

def batch_indices(key, n, batch_size):
    num_batches = n // batch_size
    perm = jrand.permutation(key, n)
    return perm[: num_batches * batch_size].reshape(num_batches, batch_size)

def evaluate(params, eval_fn, pos, charges, target, batch_size=250):
    total, count = 0.0, 0
    for start in range(0, len(pos), batch_size):
        sl = slice(start, start + batch_size)
        n = len(pos[sl])
        total += float(eval_fn(params, pos[sl], charges[sl], target[sl])) * n
        count += n
    return total / count

def train_model(cfg, data, key):
    key_init, key_shuffle = jrand.split(key)
    params = init_model(key_init, HIDDEN, N_LAYERS)
    pos_tr, q_tr, target_tr = data["train"]
    pos_va, q_va, target_va = data["val"]

    num_batches = len(pos_tr) // BATCH
    sched = optax.cosine_decay_schedule(init_value=LR, decay_steps=EPOCHS * num_batches)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    opt_state = opt.init(params)

    step = make_train_step(opt, cfg)
    eval_fn = jax.jit(lambda p, x, q, y: loss_fn(p, x, q, y, cfg))
    history = {"train": [], "val": []}

    for epoch in range(EPOCHS):
        key_shuffle, sub = jrand.split(key_shuffle)
        losses = []
        for idx in batch_indices(sub, len(pos_tr), BATCH):
            params, opt_state, loss = step(
                params, opt_state, pos_tr[idx], q_tr[idx], target_tr[idx]
            )
            losses.append(loss)

        history["train"].append(float(jnp.mean(jnp.array(losses))))
        history["val"].append(evaluate(params, eval_fn, pos_va, q_va, target_va))
        print(f"epoch {epoch:3d}  train {history['train'][-1]:.4e}  val {history['val'][-1]:.4e}")

    return params, history

def save_checkpoint(path, params, scale, history):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pkl.dump({"params": params, "scale": scale, "history": history}, f)

def load_checkpoint(path):
    with open(path, "rb") as f:
        return pkl.load(f)
      
def main():
    print(jax.devices())
    k_train, k_val, k_model = jrand.split(jrand.PRNGKey(0), 3)
    pos_tr, q_tr, a_tr = make_dataset(k_train, N_TRAIN)
    pos_va, q_va, a_va = make_dataset(k_val, N_VAL)

    scale = target_scale(a_tr)
    data = {"train": (pos_tr, q_tr, a_tr / scale),
            "val": (pos_va, q_va, a_va / scale)}

    for name, cfg in MODEL_CONFIGS.items():
        print(f"=== {name} ===")
        # same key for every model: same initial weights and batch order
        params, history = train_model(cfg, data, k_model)
        save_checkpoint(os.path.join(CKPT_DIR, f"{name}.pkl"), params, scale, history)
      
if __name__ == "__main__":
    main()
  
