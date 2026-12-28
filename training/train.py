"""Train a BPE tokenizer and a small decoder-only transformer on CPU, then export int8 weights.

    pip install jax numpy && python train.py
"""
import base64, collections, json, multiprocessing, random, time, sys
import numpy as np
from data import example

D, L, H, T, V = 96, 4, 4, 112, 384
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4500
SAVE = {int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["300", "500", str(STEPS)])}
r = random.Random(7)

# --- tokenizer: characters plus learned merges. Digits never merge, so amounts are copied digit by digit.
chars = ["<eos>", "\n"] + [chr(c) for c in range(32, 127)]
def train_bpe(texts):
    seqs = [list(t) for t in texts]; merges = []
    while len(chars) + len(merges) < V:
        c = collections.Counter()
        for s in seqs:
            for a, b in zip(s, s[1:]):
                if not any(ch.isdigit() or ch == "\n" for ch in a + b): c[a, b] += 1
        (a, b), _ = c.most_common(1)[0]; merges.append((a, b))
        seqs = [merge(s, a, b) for s in seqs]
    return merges
def merge(s, a, b):
    o, i = [], 0
    while i < len(s):
        if i + 1 < len(s) and s[i] == a and s[i + 1] == b: o.append(a + b); i += 2
        else: o.append(s[i]); i += 1
    return o
pairs = [example(r) for _ in range(3000)]
merges = train_bpe([m + "\n" + o for m, o, _ in pairs])
vocab = chars + [a + b for a, b in merges]
assert len(set(vocab)) == len(vocab)
tid = {t: i for i, t in enumerate(vocab)}
rank = {m: i for i, m in enumerate(merges)}
def encode(t):
    s = list(t)
    while True:
        c = [(rank[p], p) for p in zip(s, s[1:]) if p in rank]
        if not c: return [tid[x] for x in s]
        s = merge(s, *min(c)[1])

def batch(seed, n=64):
    r = random.Random(1_000_000 + seed)
    X = np.zeros((n, 97), np.int32); W = np.zeros((n, 96), np.float32)
    for i in range(n):
        m, o, _ = example(r); a = encode(m + "\n"); s = a + encode(o) + [0]
        assert len(s) <= 97, len(s)
        X[i, :len(s)] = s; W[i, :len(s) - 1] = .1; W[i, len(a) - 1:len(s) - 1] = 1
    return X, W

# Workers fork before jax starts its threads.
pool = multiprocessing.get_context("fork").Pool(2)
batches = pool.imap(batch, range(STEPS), chunksize=8)
import jax, jax.numpy as jnp  # noqa: E402

# --- model
def init(k):
    ks = iter(jax.random.split(k, 99)); n = lambda *s, z=.02: jax.random.normal(next(ks), s) * z
    return {"emb": n(V, D), "pos": n(T, D), "ln": jnp.ones(D), "blocks": [
        {"n1": jnp.ones(D), "qkv": n(D, 3 * D), "o": n(D, D, z=.02 / (2 * L) ** .5),
         "n2": jnp.ones(D), "up": n(D, 4 * D), "down": n(4 * D, D, z=.02 / (2 * L) ** .5)} for _ in range(L)]}
rms = lambda x, g: x * g / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
def fwd(p, x):
    B, N = x.shape; h = p["emb"][x] + p["pos"][:N]; mask = jnp.tril(jnp.ones((N, N), bool))
    for b in p["blocks"]:
        q, k, v = jnp.split(rms(h, b["n1"]) @ b["qkv"], 3, -1)
        q, k, v = (a.reshape(B, N, H, D // H).transpose(0, 2, 1, 3) for a in (q, k, v))
        a = q @ k.transpose(0, 1, 3, 2) / (D // H) ** .5
        a = jax.nn.softmax(jnp.where(mask, a, -1e9))
        h = h + (a @ v).transpose(0, 2, 1, 3).reshape(B, N, D) @ b["o"]
        h = h + jax.nn.relu(rms(h, b["n2"]) @ b["up"]) @ b["down"]
    return rms(h, p["ln"]) @ p["emb"].T
def loss(p, x, w):
    lp = jax.nn.log_softmax(fwd(p, x[:, :-1]))
    nll = -jnp.take_along_axis(lp, x[:, 1:, None], -1)[..., 0]
    return (nll * w).sum() / w.sum()
@jax.jit
def step(p, m, v, x, w, t):
    l, g = jax.value_and_grad(loss)(p, x, w)
    gn = jnp.sqrt(sum((a * a).sum() for a in jax.tree.leaves(g))); g = jax.tree.map(lambda a: a * jnp.minimum(1, 1 / gn), g)
    lr = 2e-3 * jnp.minimum(1, t / 200) * (.05 + .95 * (.5 + .5 * jnp.cos(jnp.pi * t / STEPS)))
    m = jax.tree.map(lambda m, g: .9 * m + .1 * g, m, g); v = jax.tree.map(lambda v, g: .98 * v + .02 * g * g, v, g)
    p = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - .9 ** t) / (jnp.sqrt(v / (1 - .98 ** t)) + 1e-8) + 1e-3 * p), p, m, v)
    return p, m, v, l
def q8(a):
    a = np.asarray(a); s = float(np.abs(a).max() / 127) or 1.0
    return {"shape": list(a.shape), "scale": s, "data": base64.b64encode(np.round(a / s).astype(np.int8).tobytes()).decode()}
def export(p, t, l):
    f = lambda a: [round(float(x), 5) for x in a]
    json.dump({"step": t, "loss": round(l, 4), "emb": q8(p["emb"]), "pos": q8(p["pos"]), "ln": f(p["ln"]),
        "blocks": [{k: (f(v) if v.ndim == 1 else q8(v)) for k, v in b.items()} for b in p["blocks"]]},
        open(f"../src/model/weights-{t}.json", "w"), separators=(",", ":"))

p = init(jax.random.key(0)); z = jax.tree.map(jnp.zeros_like, p); m, v = z, z
print("params", sum(a.size for a in jax.tree.leaves(p)), flush=True)
json.dump({"d": D, "layers": L, "heads": H, "ctx": T, "vocab": vocab, "merges": merges}, open("../src/model/config.json", "w"), separators=(",", ":"))
# held-out benchmark: separate seed
hr = random.Random(20261228)
json.dump([dict(memo=a, target=c) for a, _, c in (example(hr) for _ in range(300))], open("../src/model/heldout.json", "w"), indent=0)
t0, avg = time.time(), 0
for t in range(1, STEPS + 1):
    X, W = next(batches); p, m, v, l = step(p, m, v, X, W, t)
    if t % 100 == 0: avg = float(l); print(t, round(avg, 4), round(time.time() - t0), flush=True)
    if t in SAVE:
        export(p, t, float(l))
        x = encode("lunch at Brook Cafe, $18.40 for the client\n")
        json.dump({"step": t, "ids": x, "logits": [round(float(a), 3) for a in fwd(p, jnp.array([x]))[0, -1]]}, open("../src/model/parity.json", "w"))
