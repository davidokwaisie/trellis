import config from "./model/config.json" with { type: "json" };

export const vocab: string[] = config.vocab;
export const EOS = 0;
const ids = new Map(vocab.map((t, i) => [t, i]));
const ranks = new Map(config.merges.map(([a, b], i) => [a + "\0" + b, i]));

/** Byte-pair encoding: repeatedly apply the earliest-learned merge that still fits. */
export function encode(text: string): number[] {
  let parts = [...text].filter((c) => ids.has(c));
  for (;;) {
    let best = Infinity;
    for (let i = 0; i + 1 < parts.length; i++) best = Math.min(best, ranks.get(parts[i] + "\0" + parts[i + 1]) ?? Infinity);
    if (best === Infinity) return parts.map((p) => ids.get(p)!);
    const [a, b] = config.merges[best], next: string[] = [];
    for (let i = 0; i < parts.length; i++) {
      if (parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]);
    }
    parts = next;
  }
}
