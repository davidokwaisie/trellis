/** A decoder-only transformer in plain TypeScript: int8 weights in, next-token logits out, with a key/value cache. */
import config from "./model/config.json" with { type: "json" };

type Packed = { shape: number[]; scale: number; data: string };
export type Weights = { step: number; loss: number; emb: Packed; pos: Packed; ln: number[]; blocks: { n1: number[]; n2: number[]; qkv: Packed; o: Packed; up: Packed; down: Packed }[] };

const { d: D, heads: H, ctx: CTX } = config, V = config.vocab.length, HD = D / H;
export const CONTEXT = CTX;

function unpack({ data, scale }: Packed): Float32Array {
  const raw = atob(data), out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = ((raw.charCodeAt(i) << 24) >> 24) * scale;
  return out;
}

/** y = x · M, where M is stored row by row. */
function mul(x: Float32Array, m: Float32Array, cols: number): Float32Array {
  const y = new Float32Array(cols);
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    if (xi !== 0) for (let j = 0, k = i * cols; j < cols; j++, k++) y[j] += xi * m[k];
  }
  return y;
}

function norm(x: Float32Array, gain: number[]): Float32Array {
  let s = 0;
  for (const v of x) s += v * v;
  const r = 1 / Math.sqrt(s / x.length + 1e-6);
  return x.map((v, i) => v * gain[i] * r);
}

export class Model {
  readonly step: number;
  private emb; private pos; private ln; private blocks;
  constructor(w: Weights) {
    this.step = w.step;
    this.emb = unpack(w.emb); this.pos = unpack(w.pos); this.ln = w.ln;
    this.blocks = w.blocks.map((b) => ({ n1: b.n1, n2: b.n2, qkv: unpack(b.qkv), o: unpack(b.o), up: unpack(b.up), down: unpack(b.down) }));
  }

  /** Starts a sequence. Each call feeds one token and returns logits for the next. */
  session() {
    const cache = this.blocks.map(() => ({ k: new Float32Array(CTX * D), v: new Float32Array(CTX * D) }));
    let t = 0;
    return (token: number): Float32Array => {
      if (t >= CTX) throw new Error(`The model can only read ${CTX} tokens.`);
      const h = new Float32Array(D);
      for (let i = 0; i < D; i++) h[i] = this.emb[token * D + i] + this.pos[t * D + i];
      this.blocks.forEach((b, layer) => {
        const { k: K, v: VV } = cache[layer], qkv = mul(norm(h, b.n1), b.qkv, 3 * D), mix = new Float32Array(D);
        K.set(qkv.subarray(D, 2 * D), t * D);
        VV.set(qkv.subarray(2 * D), t * D);
        for (let head = 0; head < H; head++) {
          const o = head * HD, w = new Float32Array(t + 1);
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            for (let i = o; i < o + HD; i++) dot += qkv[i] * K[s * D + i];
            w[s] = dot / Math.sqrt(HD);
          }
          softmax(w);
          for (let s = 0; s <= t; s++) for (let i = o; i < o + HD; i++) mix[i] += w[s] * VV[s * D + i];
        }
        const a = mul(mix, b.o, D);
        for (let i = 0; i < D; i++) h[i] += a[i];
        const m = mul(mul(norm(h, b.n2), b.up, 4 * D).map((x) => Math.max(0, x)), b.down, D);
        for (let i = 0; i < D; i++) h[i] += m[i];
      });
      t++;
      const f = norm(h, this.ln), logits = new Float32Array(V);
      for (let v = 0; v < V; v++) for (let i = 0; i < D; i++) logits[v] += f[i] * this.emb[v * D + i];
      return logits;
    };
  }
}

/** In place. */
export function softmax(x: Float32Array): Float32Array {
  let max = -Infinity, sum = 0;
  for (const v of x) if (v > max) max = v;
  for (let i = 0; i < x.length; i++) sum += x[i] = Math.exp(x[i] - max);
  for (let i = 0; i < x.length; i++) x[i] /= sum;
  return x;
}
