/**
 * Compiles a flat JSON schema into a state machine over characters, then into a yes/no mask over the model's tokens.
 *
 * Tokens rarely line up with JSON: one token might be `","category":"m`. So each token is walked through the machine
 * character by character, and is legal only if every character is.
 */
import { EOS, vocab } from "./tokenizer.ts";

export type Field =
  | { name: string; type: "string"; max: number }
  | { name: string; type: "enum"; values: string[] }
  | { name: string; type: "amount" }
  | { name: string; type: "boolean" };

type Edge = { on: (c: string) => boolean; to: number };
export type Position = string;

const digit = (c: string) => c >= "0" && c <= "9";
const letter = (c: string) => c >= " " && c <= "~" && c !== '"' && c !== "\\";

export class Grammar {
  private edges: Edge[][] = [];
  private end: number;
  private masks = new Map<Position, Uint8Array>();
  readonly start: Position;

  constructor(fields: Field[]) {
    let at = this.node();
    this.start = String(at);
    fields.forEach((f, i) => {
      at = this.text(at, `${i ? "," : "{"}${JSON.stringify(f.name)}:`);
      if (f.type === "string") at = this.string(at, f.max);
      else if (f.type === "amount") at = this.amount(at);
      else {
        const options = f.type === "enum" ? f.values.map((v) => JSON.stringify(v)) : ["true", "false"];
        if (!options.length) throw new Error(`"${f.name}" needs at least one allowed value.`);
        const join = this.node();
        for (const o of options) this.text(at, o, join);
        at = join;
      }
    });
    this.end = this.text(at, "}");
  }

  private node() { return this.edges.push([]) - 1; }
  private link(from: number, on: Edge["on"], to = this.node()) { this.edges[from].push({ on, to }); return to; }
  private text(at: number, s: string, last?: number) {
    [...s].forEach((c, i) => { at = this.link(at, (x) => x === c, i === s.length - 1 && last !== undefined ? last : this.node()); });
    return at;
  }
  private string(at: number, max: number) {
    const close = this.node();
    at = this.text(at, '"');
    for (let i = 0; i < max; i++) { at = this.link(at, letter); this.link(at, (c) => c === '"', close); }
    return close;
  }
  /** Up to seven digits with no leading zero, then exactly two decimals. */
  private amount(at: number) {
    const dot = this.node(), zero = this.link(at, (c) => c === "0");
    this.link(zero, (c) => c === ".", dot);
    at = this.link(at, (c) => digit(c) && c !== "0");
    for (let i = 0; i < 7; i++) { this.link(at, (c) => c === ".", dot); if (i < 6) at = this.link(at, digit); }
    return this.link(this.link(dot, digit), digit);
  }

  /** Follows text from a position. Null means the text breaks the grammar. */
  advance(from: Position, text: string): Position | null {
    let live = from.split(",").map(Number);
    for (const c of text) {
      const next = new Set<number>();
      for (const s of live) for (const e of this.edges[s]) if (e.on(c)) next.add(e.to);
      if (!next.size) return null;
      live = [...next].sort((a, b) => a - b);
    }
    return live.join(",");
  }
  finished(p: Position) { return p.split(",").map(Number).includes(this.end); }
  accepts(text: string) { const p = this.advance(this.start, text); return p !== null && this.finished(p); }

  /** 1 for every token that keeps the output legal. Cached, since the same positions recur. */
  mask(p: Position): Uint8Array {
    let m = this.masks.get(p);
    if (!m) {
      m = Uint8Array.from(vocab, (t, i) => (i === EOS ? +this.finished(p) : +(this.advance(p, t) !== null)));
      this.masks.set(p, m);
    }
    return m;
  }
}
