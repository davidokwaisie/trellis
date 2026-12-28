/** `npm run bench`: scores every checkpoint on held-out memos, with and without the grammar. */
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { generate } from "./decode.ts";
import { Grammar } from "./grammar.ts";
import { Model } from "./model.ts";
import { expense } from "./schema.ts";

type Row = { memo: string; target: Record<string, unknown> };
const dir = new URL("./model/", import.meta.url);
const rows: Row[] = JSON.parse(readFileSync(new URL("heldout.json", dir), "utf8"));
const grammar = new Grammar(expense());
const same = (a: Record<string, unknown>, b: Record<string, unknown>) => Object.keys(b).every((k) => a[k] === b[k]);
/** Chance that a wrong record was fought harder by the grammar than a right one. 0.5 means no signal. */
const auc = (bad: number[], good: number[]) =>
  bad.length && good.length ? bad.reduce((s, b) => s + good.reduce((t, g) => t + (b > g ? 1 : b === g ? 0.5 : 0), 0), 0) / (bad.length * good.length) : null;

function score(file: string) {
  const model = new Model(JSON.parse(readFileSync(new URL(file, dir), "utf8")));
  return [0, 1].flatMap((temperature) => [false, true].map((constrain) => {
    let valid = 0, correct = 0;
    const bad: number[] = [], good: number[] = [];
    rows.forEach((r, i) => {
      const o = generate(model, grammar, r.memo, { constrain, temperature, seed: i + 1 });
      const right = o.valid && same(JSON.parse(o.text), r.target);
      if (o.valid) valid++;
      if (right) correct++;
      (right ? good : bad).push(Math.max(...o.steps.map((s) => s.pruned)));
    });
    return { step: model.step, temperature, constrain, n: rows.length, valid, correct, pruningAuc: constrain ? auc(bad, good) : null };
  }));
}
type Score = ReturnType<typeof score>;

if (isMainThread) {
  const files = readdirSync(dir).filter((f) => f.startsWith("weights-"));
  const all = await Promise.all(files.map((f) => new Promise<Score>((ok, fail) => {
    new Worker(new URL(import.meta.url), { workerData: f }).once("message", ok).once("error", fail);
  })));
  const out = all.flat().sort((a, b) => a.step - b.step);
  console.table(out);
  writeFileSync(new URL("results.json", dir), JSON.stringify(out, null, 1) + "\n");
} else parentPort!.postMessage(score(workerData));
