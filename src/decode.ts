import type { Grammar } from "./grammar.ts";
import { CONTEXT, softmax, type Model } from "./model.ts";
import { EOS, encode, vocab } from "./tokenizer.ts";

export type Candidate = { token: string; p: number; legal: boolean; chosen: boolean };
export type Step = { token: string; candidates: Candidate[]; /** Probability the model put on illegal tokens. */ pruned: number; legalCount: number };
export type Output = { text: string; steps: Step[]; valid: boolean };

export function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates one record. The grammar is always tracked, but tokens are only pruned when `constrain` is set.
 * Temperature 0 always takes the likeliest token.
 */
export function generate(model: Model, grammar: Grammar, memo: string, opts: { constrain: boolean; temperature: number; seed?: number; width?: number }): Output {
  const next = model.session(), random = rng(opts.seed ?? 1), prompt = encode(memo.replaceAll("\n", " ") + "\n");
  let logits!: Float32Array;
  for (const id of prompt) logits = next(id);
  const steps: Step[] = [];
  let text = "", at: string | null = grammar.start;
  for (let used = prompt.length; used < CONTEXT; used++) {
    const p = softmax(logits.slice()), legal: Uint8Array | null = at === null ? null : grammar.mask(at);
    const open = (i: number) => !opts.constrain || legal![i] === 1;
    const pick = choose(logits, open, opts.temperature, random);
    let pruned = 0, legalCount = 0;
    for (let i = 0; i < p.length; i++) if (legal?.[i]) legalCount++; else pruned += p[i];
    const order = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, opts.width ?? 5);
    if (!order.includes(pick)) order[order.length - 1] = pick;
    steps.push({
      token: vocab[pick], pruned: Math.min(1, pruned), legalCount,
      candidates: order.map((i) => ({ token: vocab[i], p: p[i], legal: legal?.[i] === 1, chosen: i === pick })),
    });
    if (pick === EOS) break;
    text += vocab[pick];
    if (at !== null) at = grammar.advance(at, vocab[pick]);
    if (used + 1 < CONTEXT) logits = next(pick);
  }
  return { text, steps, valid: steps.at(-1)?.token === vocab[EOS] && grammar.accepts(text) };
}

function choose(logits: Float32Array, open: (i: number) => boolean, temperature: number, random: () => number): number {
  let best = -1;
  for (let i = 0; i < logits.length; i++) if (open(i) && (best < 0 || logits[i] > logits[best])) best = i;
  if (temperature <= 0) return best;
  const w = logits.map((l, i) => (open(i) ? Math.exp((l - logits[best]) / temperature) : 0));
  let r = random() * w.reduce((a, b) => a + b, 0);
  for (let i = 0; i < w.length; i++) if (w[i] > 0 && (r -= w[i]) <= 0) return i;
  return best;
}
