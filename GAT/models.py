import jax
import jax.numpy as jnp
import jax.random as jrand
from data import pair_displacements

SUM_SCALE = 23.0

def init_mlp(key, sizes):
    keys = jrand.split(key, len(sizes) - 1)
    params = []
    for k, (fan_in, fan_out) in zip(keys, zip(sizes[:-1], sizes[1:])):
        W = jrand.normal(k, (fan_in, fan_out)) * jnp.sqrt(2 / fan_in)
        params.append((W, jnp.zeros((fan_out,))))
    return params

def apply_mlp(params, x):
    for W, b in params[:-1]:
        x = jax.nn.relu(x @ W + b)
    W, b = params[-1]
    return x @ W + b
  
def init_model(key, hidden, n_layers):
    D = 2 * hidden + 1
    keys = jrand.split(key, n_layers + 3)

    embed = init_mlp(keys[0], [1, hidden])
    layers = []
    for l in range(n_layers):
        k1, k2, k3 = jrand.split(keys[l + 1], 3)
        layers.append({
            "edge":  init_mlp(k1, [D, hidden, hidden]),
            "score": init_mlp(k2, [D, hidden, 1]),
            "node":  init_mlp(k3, [2 * hidden, hidden, hidden]),
        })

    readout = {
        "weight": init_mlp(keys[-2], [D, hidden, 1]),
        "score":  init_mlp(keys[-1], [D, hidden, 1]),
    }
  
    small = [readout["weight"], readout["score"]] + [l["score"] for l in layers]
    for mlp in small:
        W, b = mlp[-1]
        mlp[-1] = (W * 0.01, b)

    return {"embed": embed, "layers": layers, "readout": readout}

def pair_features(h, d2):
    n, H = h.shape
    hi = jnp.broadcast_to(h[:, None, :], (n, n, H))
    hj = jnp.broadcast_to(h[None, :, :], (n, n, H))
    return jnp.concatenate([hi, hj, d2[..., None]], axis=-1)

def neighbor_mask(d2, cutoff):
    not_self = ~jnp.eye(d2.shape[0], dtype=bool)
    if cutoff is None:
        return not_self
    return not_self & (d2 < cutoff**2)

def masked_softmax(s, m):
    probs = jax.nn.softmax(jnp.where(m, s, -jnp.inf), axis=-1)
    return jnp.where(m, probs, 0.0)

def gates(s, m):
    return jnp.where(m, jax.nn.sigmoid(s), 0.0)
  
AGG = {
    "sum":          lambda s, m: jnp.where(m, 1.0, 0.0) / SUM_SCALE,
    "softmax":      masked_softmax,
    "sigmoid":      lambda s, m: gates(s, m) / SUM_SCALE,
    "softmax_gain": lambda s, m: (masked_softmax(s, m)
                                  * jnp.sum(gates(s, m), axis=-1, keepdims=True)
                                  / SUM_SCALE)}

def aggregate(scores, values, mask, mode):
    alpha = AGG[mode](scores, mask)
    return jnp.einsum("ij,ijd->id", alpha, values), alpha
  
def message_passing_layer(layer, h, d2, mask, mode):
    feats = pair_features(h, d2)
    msgs = apply_mlp(layer["edge"], feats)
    scores = apply_mlp(layer["score"], feats).squeeze(-1)
    agg, _ = aggregate(scores, msgs, mask, mode)
    return h + apply_mlp(layer["node"], jnp.concatenate([h, agg], axis=-1))

def readout(readout_params, h, diff, d2, mask, mode):
    feats = pair_features(h, d2)
    w = apply_mlp(readout_params["weight"], feats).squeeze(-1)
    scores = apply_mlp(readout_params["score"], feats).squeeze(-1)
    return aggregate(scores, w[..., None] * diff, mask, mode)

def forward(params, pos, charges, cfg):
    """Returns (accel (n, 2), readout attention (n, n)) for one system."""
    diff, d2 = pair_displacements(pos)
    mask = neighbor_mask(d2, cfg["cutoff"])
    h = apply_mlp(params["embed"], charges[..., None])
    for layer in params["layers"]:
        h = message_passing_layer(layer, h, d2, mask, cfg["mode"])
    return readout(params["readout"], h, diff, d2, mask, cfg["mode"])

MODEL_CONFIGS = {
    "cutoff":           {"mode": "sum",          "cutoff": 0.5},
    "full":             {"mode": "sum",          "cutoff": None},
    "gat_softmax":      {"mode": "softmax",      "cutoff": None},
    "gat_sigmoid":      {"mode": "sigmoid",      "cutoff": None},
    "gat_softmax_gain": {"mode": "softmax_gain", "cutoff": None},
}
