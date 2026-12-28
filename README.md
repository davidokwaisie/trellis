# Trellis

**A grammar can force a language model to write valid JSON. It can't force a right answer.**

![Trellis](docs/screenshot.png)

A 490,848-parameter transformer, trained from scratch, turns expense notes into JSON records in your browser. You see the model's top candidates for every token, and which ones the grammar cuts. Switch the grammar off, turn up the randomness, or swap in a barely trained checkpoint and watch what breaks.

## Results

300 held-out notes, scored with `npm run bench`:

| Training steps | Randomness | Valid, grammar off | Valid, grammar on | Right, grammar off | Right, grammar on |
|---|---|---|---|---|---|
| 300 | none | 298 | 300 | 14 | 14 |
| 300 | 1.0 | 238 | 300 | 1 | 2 |
| 500 | none | 300 | 300 | 230 | 230 |
| 500 | 1.0 | 276 | 300 | 132 | 141 |
| 4,500 | none | 300 | 300 | 299 | 299 |
| 4,500 | 1.0 | 300 | 300 | 297 | 297 |

The grammar makes output valid every time. It barely changes how often the output is *right*.

**A result that didn't pan out:** it would be handy if heavy pruning by the grammar flagged wrong records. For the 300 and 500-step checkpoints, which make enough mistakes to measure, it doesn't: the AUC runs from 0.27 to 0.54, where 0.5 is a coin toss.

## How it works

- **Model** ([`src/model.ts`](src/model.ts)): four layers, four heads, 384 tokens. Inference is plain TypeScript with a key/value cache and int8 weights. No ML library.
- **Grammar** ([`src/grammar.ts`](src/grammar.ts)): the schema compiles to a state machine over characters. Tokens rarely line up with JSON (one token is `","category":"`), so each token is walked through the machine character by character to decide if it's legal.
- **Training** ([`training/train.py`](training/train.py)): tokenizer, model and optimizer in one JAX file. It takes about 13 minutes on a 4-core CPU.

The tests check that the browser model matches the logits from training, and that random legal tokens always end in a valid record.

## Limits

The training notes and vendors are synthetic and follow a handful of templates. The model is good at notes like those and poor at anything else. It's a demo of constrained decoding, not an expense tool.

## Run it

```sh
npm install
npm run dev
npm test
npm run bench
```

To retrain: `cd training && pip install jax numpy && python train.py`
