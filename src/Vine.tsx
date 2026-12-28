import { useEffect, useRef, useState } from "react";
import type { Step } from "./decode.ts";

const COL = 104, ROW = 46, TOP = 34, W = 88;
const label = (t: string) => (t === "<eos>" ? "end" : t.replaceAll(" ", "␣"));
/** Long tokens differ at the end, so that is the part to keep. */
const short = (t: string) => (t.length > 10 ? "…" + t.slice(-9) : t);
const share = (p: number) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);

/** One column per generated token. Rows are the model's favorite candidates, likeliest at the top. */
export function Vine({ steps, constrained }: { steps: Step[]; constrained: boolean }) {
  const [shown, setShown] = useState(steps.length);
  const [at, setAt] = useState(0);
  const box = useRef<HTMLDivElement>(null), first = useRef(true);

  useEffect(() => {
    setAt(0);
    if (first.current || matchMedia("(prefers-reduced-motion: reduce)").matches) { first.current = false; setShown(steps.length); return; }
    let n = 0;
    setShown(0);
    box.current!.scrollLeft = 0;
    const t = setInterval(() => {
      setShown(++n);
      const el = box.current;
      if (el) el.scrollLeft = Math.max(0, n * COL - el.clientWidth + COL);
      if (n >= steps.length) clearInterval(t);
    }, 55);
    return () => clearInterval(t);
  }, [steps]);

  const spot = (i: number) => ({ x: i * COL + W / 2 + 8, y: TOP + steps[i].candidates.findIndex((c) => c.chosen) * ROW });
  let path = "";
  for (let i = 0; i < Math.min(shown, steps.length); i++) {
    const { x, y } = spot(i);
    path += i ? ` C${x - COL / 2} ${spot(i - 1).y} ${x - COL / 2} ${y} ${x} ${y}` : `M${x} ${y}`;
  }
  const s = steps[Math.min(at, steps.length - 1)];
  const move = (d: number) => {
    const n = Math.max(0, Math.min(steps.length - 1, at + d));
    setAt(n);
    const el = box.current!;
    el.scrollLeft = Math.max(0, n * COL - el.clientWidth / 2);
  };

  return (
    <figure className="vine">
      <div className="scroll" ref={box} tabIndex={0} aria-label="Token by token view. Use the arrow keys to step through."
        onKeyDown={(e) => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (d) { e.preventDefault(); move(d); } }}>
        <svg width={steps.length * COL + 16} height={TOP + 5 * ROW} aria-hidden="true">
          {steps.slice(0, shown).map((_, i) => <rect key={i} x={i * COL + 4} y="2" width={W + 8} height={TOP + 5 * ROW - 10} rx="10" className={i === at ? "col on" : "col"} onPointerEnter={() => setAt(i)} />)}
          <path d={path} className="stem" />
          {steps.slice(0, shown).map((s, i) => (
            <g key={i} onPointerEnter={() => setAt(i)}>
              {s.candidates.map((c, j) => (
                <g key={j} transform={`translate(${i * COL + 8} ${TOP + j * ROW - 18})`} className={c.chosen ? c.legal ? "chosen" : "chosen broken" : c.legal ? "legal" : "illegal"}>
                  <rect width={W} height="36" rx="18" />
                  <text x={W / 2} y="16" textAnchor="middle">{short(label(c.token))}</text>
                  <text x={W / 2} y="29" textAnchor="middle" className="p">{share(c.p)}</text>
                  {!c.legal && !c.chosen && <line x1="12" x2={W - 12} y1="12" y2="12" />}
                </g>
              ))}
            </g>
          ))}
        </svg>
      </div>
      <figcaption>
        <span>Token {at + 1} of {steps.length}: <b>{label(s.token)}</b>. {s.legalCount ? `${s.legalCount} of 384 tokens fit the schema here.` : "The output has already broken the schema."} {s.legalCount > 0 && `The model put ${share(s.pruned)} of its bet on tokens that don’t fit${constrained ? ", and the grammar cut them." : "."}`}</span>
        <span className="key"><i className="k chosen" />Picked <i className="k legal" />Fits <i className="k illegal" />Breaks the schema</span>
      </figcaption>
    </figure>
  );
}
