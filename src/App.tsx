import "@fontsource-variable/familjen-grotesk";
import "@fontsource-variable/jetbrains-mono";
import { useEffect, useMemo, useState } from "react";
import { generate } from "./decode.ts";
import { Grammar } from "./grammar.ts";
import { CONTEXT, Model, type Weights } from "./model.ts";
import heldout from "./model/heldout.json" with { type: "json" };
import results from "./model/results.json" with { type: "json" };
import { CATEGORIES, expense } from "./schema.ts";
import { encode } from "./tokenizer.ts";
import { Vine } from "./Vine.tsx";

const files = import.meta.glob<{ default: Weights }>("./model/weights-*.json");
const STEPS = Object.keys(files).map((f) => Number(f.match(/\d+/)![0])).sort((a, b) => a - b);
const cache = new Map<number, Model>();
async function loadModel(step: number) {
  if (!cache.has(step)) cache.set(step, new Model((await files[`./model/weights-${step}.json`]()).default));
  return cache.get(step)!;
}
const SAMPLES = [0, 1, 2, 3].map((i) => heldout[i]);
const commas = (n: number) => n.toLocaleString("en-US");
const sameMemo = (memo: string) => heldout.find((h) => h.memo === memo)?.target as Record<string, unknown> | undefined;

export function App() {
  const [step, setStep] = useState(STEPS[0]);
  const [model, setModel] = useState<Model | null>(null);
  const [error, setError] = useState("");
  const [memo, setMemo] = useState(SAMPLES[0].memo);
  const [constrain, setConstrain] = useState(true);
  const [temperature, setTemperature] = useState(1);
  const [seed, setSeed] = useState(1);
  const [cats, setCats] = useState(CATEGORIES);

  useEffect(() => {
    let live = true;
    loadModel(step).then((m) => { if (live) { setModel(m); setError(""); } }, () => { if (live) setError("The model file didn’t load. Reload the page to try again."); });
    return () => { live = false; };
  }, [step]);

  const grammar = useMemo(() => new Grammar(expense(cats)), [cats]);
  // A full record needs about 50 tokens, so the note can use what is left of the context window.
  const tooLong = useMemo(() => encode(memo + "\n").length > CONTEXT - 60, [memo]);
  const out = useMemo(() => (model && memo.trim() && !tooLong ? generate(model, grammar, memo.trim(), { constrain, temperature, seed }) : null), [model, grammar, memo, constrain, temperature, seed, tooLong]);
  const target = sameMemo(memo.trim());
  const record = out?.valid ? (JSON.parse(out.text) as Record<string, unknown>) : null;
  const wrong = record && target ? Object.keys(target).filter((k) => record[k] !== target[k]) : [];
  const toggle = (c: string) => setCats(cats.includes(c) ? cats.filter((x) => x !== c) : CATEGORIES.filter((x) => x === c || cats.includes(x)));

  const early = results.find((r) => r.step === STEPS[0] && r.temperature === 0 && r.constrain)!;

  return (
    <main>
      <header className="band top">
        <p className="brand">Trellis</p>
        <h1>A grammar can force valid JSON. It can’t force a right answer.</h1>
        <p className="lead">This is a real language model with 490,848 parameters, trained from scratch and running in your browser. It turns expense notes into records. The grammar cuts away every token that would break the format, and you can watch it happen.</p>
      </header>

      <section className="band controls">
        <div className="wide">
          <label htmlFor="memo">Expense note</label>
          <input id="memo" value={memo} maxLength={120} onChange={(e) => setMemo(e.target.value)} />
          <div className="row">{SAMPLES.map((s) => <button key={s.memo} aria-pressed={s.memo === memo} onClick={() => setMemo(s.memo)}>{s.memo}</button>)}</div>
        </div>
        <div>
          <span className="lab" id="tr">Training</span>
          <div className="seg" role="group" aria-labelledby="tr">{STEPS.map((s) => <button key={s} aria-pressed={s === step} onClick={() => setStep(s)}>{commas(s)} steps</button>)}</div>
        </div>
        <div>
          <span className="lab" id="gr">Grammar</span>
          <div className="seg" role="group" aria-labelledby="gr"><button aria-pressed={constrain} onClick={() => setConstrain(true)}>On</button><button aria-pressed={!constrain} onClick={() => setConstrain(false)}>Off</button></div>
        </div>
        <div>
          <label htmlFor="temp">Randomness: {temperature === 0 ? "none" : temperature.toFixed(1)}</label>
          <input id="temp" type="range" min="0" max="2" step="0.1" value={temperature} onChange={(e) => setTemperature(+e.target.value)} />
        </div>
        <button className="go" onClick={() => setSeed(seed + 1)} disabled={!out || temperature === 0}>Grow another</button>
      </section>

      {error ? <p role="alert" className="band wait">{error}</p>
        : !model ? <p className="band wait">Loading the model…</p>
        : !out ? <p className="band wait">{tooLong ? "That note is too long for this model. Try a shorter one." : "Type an expense note to begin."}</p>
        : (
          <>
            <Vine steps={out.steps} constrained={constrain} />
            <section className="band result" aria-live="polite">
              <div>
                <h2>{!out.valid ? "Broken JSON" : !target ? "Valid JSON" : wrong.length ? "Valid JSON, wrong answer" : "Valid JSON, right answer"}</h2>
                <pre>{record ? JSON.stringify(record, null, 2) : out.text}</pre>
              </div>
              <div>
                {target ? (
                  <table>
                    <thead><tr><th>Field</th><th>Model</th><th>Answer</th></tr></thead>
                    <tbody>{Object.entries(target).map(([k, v]) => <tr key={k} className={record && wrong.includes(k) ? "bad" : ""}><td>{k}</td><td>{record ? String(record[k]) : "unreadable"}</td><td>{String(v)}</td></tr>)}</tbody>
                  </table>
                ) : <p>This note isn’t in the test set, so there is no known answer to check against. The model only ever saw notes like the examples, with invented vendor names, so expect it to stumble on anything else.</p>}
              </div>
            </section>
          </>
        )}

      <section className="band schema">
        <div>
          <h2>Take a category away</h2>
          <p>Remove the category the model wants. With the grammar on, it has to settle for another one, and nothing in the record tells you so. That is how a missing enum value turns into bad data.</p>
        </div>
        <div className="row chips">
          {CATEGORIES.map((c) => <button key={c} aria-pressed={cats.includes(c)} disabled={cats.length === 1 && cats.includes(c)} onClick={() => toggle(c)}>{c}</button>)}
        </div>
      </section>

      <section className="band scores">
        <h2>After {commas(early.step)} training steps, {early.valid} of {early.n} records were valid and {early.correct} were right</h2>
        <p>Every checkpoint was scored on the same {early.n} notes it had never seen. The grammar fixes the format at every stage. Only training fixes the content.</p>
        <div className="row pick">
          <Scores temperature={0} title="No randomness" /><Scores temperature={1} title="Randomness at 1.0" />
        </div>
      </section>

      <footer className="band">
        <p><b>How it works.</b> The schema compiles to a state machine over characters. A token like <code>","category":"</code> crosses several parts of the schema at once, so each of the 384 tokens is walked through the machine letter by letter to decide if it fits. Tokens that don’t fit are removed before one is picked. All notes and vendors are synthetic.</p>
      </footer>
    </main>
  );
}

function Scores({ temperature, title }: { temperature: number; title: string }) {
  const get = (step: number, constrain: boolean) => results.find((r) => r.step === step && r.temperature === temperature && r.constrain === constrain)!;
  const cell = (n: number, of: number, kind: string) => <td><div className="bar"><i className={kind} style={{ width: `calc((100% - 52px) * ${n / of})` }} /><b>{n}</b></div></td>;
  return (
    <div className="scroll">
      <h3>{title}</h3>
      <table>
        <thead><tr><th>Steps</th><th>Grammar</th><th>Valid JSON</th><th>Right answer</th></tr></thead>
        <tbody>{STEPS.flatMap((s) => [false, true].map((c) => { const r = get(s, c); return <tr key={s + String(c)}><td>{c ? "" : commas(s)}</td><td>{c ? "On" : "Off"}</td>{cell(r.valid, r.n, "v")}{cell(r.correct, r.n, "r")}</tr>; }))}</tbody>
      </table>
    </div>
  );
}
