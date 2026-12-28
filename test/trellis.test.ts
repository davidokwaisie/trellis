import { existsSync, readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { generate, rng } from "../src/decode.ts";
import { Grammar } from "../src/grammar.ts";
import { Model } from "../src/model.ts";
import { CATEGORIES, expense } from "../src/schema.ts";
import { EOS, encode, vocab } from "../src/tokenizer.ts";

const dir = new URL("../src/model/", import.meta.url);
const read = (f: string) => JSON.parse(readFileSync(new URL(f, dir), "utf8"));
const rows = read("heldout.json") as { memo: string; target: Record<string, unknown> }[];
const files = readdirSync(dir).filter((f) => f.startsWith("weights-"));
const good = '{"vendor":"Brook Cafe","category":"meals","amount":18.40,"currency":"USD","billable":true}';
const g = new Grammar(expense());

describe("grammar", () => {
  it("accepts a correct record", () => expect(g.accepts(good)).toBe(true));
  it.each([
    ["an unknown category", good.replace("meals", "pets")], ["a leading zero", good.replace("18.40", "018.40")],
    ["one decimal", good.replace("18.40", "18.4")], ["an empty vendor", good.replace("Brook Cafe", "")],
    ["a missing brace", good.slice(0, -1)], ["trailing text", good + " "], ["an unescaped quote", good.replace("Brook", 'Br"ok')],
    ["an overlong vendor", good.replace("Brook Cafe", "x".repeat(33))],
  ])("rejects %s", (_, text) => expect(g.accepts(text)).toBe(false));
  it("allows tokens that cross field boundaries, and only when they fit", () => {
    const id = vocab.indexOf('","category":"');
    expect(id).toBeGreaterThan(0);
    expect(g.mask(g.advance(g.start, '{"vendor":"Brook')!)[id]).toBe(1);
    expect(g.mask(g.advance(g.start, '{"vendor":"')!)[id]).toBe(0);
  });
  it("never dead-ends: random legal tokens always reach a valid record", () => {
    const r = rng(1);
    for (let run = 0; run < 100; run++) {
      let at = g.start, text = "";
      for (;;) {
        const m = g.mask(at), open = [...m.keys()].filter((i) => m[i]);
        expect(open.length).toBeGreaterThan(0);
        const pick = open[Math.floor(r() * open.length)];
        if (pick === EOS) break;
        text += vocab[pick];
        at = g.advance(at, vocab[pick])!;
      }
      expect(Object.keys(JSON.parse(text))).toEqual(["vendor", "category", "amount", "currency", "billable"]);
    }
  });
});

describe("model", () => {
  const parity = read("parity.json") as { step: number; ids: number[]; logits: number[] };
  it("tokenizes exactly like the Python trainer", () => expect(encode("lunch at Brook Cafe, $18.40 for the client\n")).toEqual(parity.ids));
  it.skipIf(!existsSync(new URL(`weights-${parity.step}.json`, dir)))("matches the logits from training, within int8 rounding", () => {
    const next = new Model(read(`weights-${parity.step}.json`)).session();
    let out!: Float32Array;
    for (const id of parity.ids) out = next(id);
    const gap = parity.logits.map((l, i) => Math.abs(l - out[i]));
    expect(gap.reduce((a, b) => a + b, 0) / gap.length).toBeLessThan(0.25);
    expect(out.indexOf(Math.max(...out))).toBe(parity.logits.indexOf(Math.max(...parity.logits)));
  });
});

describe.each(files)("%s", (f) => {
  const model = new Model(read(f));
  it("is always valid with the grammar on, even at high temperature and with a cut-down schema", () => {
    for (const grammar of [g, new Grammar(expense([CATEGORIES[1]], ["GBP"]))])
      rows.slice(0, 20).forEach((r, i) => expect(generate(model, grammar, r.memo, { constrain: true, temperature: 2, seed: i }).valid).toBe(true));
  });
});
