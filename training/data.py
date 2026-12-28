"""Synthetic expense memos -> JSON records. Every name here is generated; no real companies or people."""
import json, random

CATS = {
    "meals": ["lunch", "team dinner", "coffee", "breakfast", "working lunch", "catering"],
    "travel": ["taxi", "train ticket", "flight", "airport parking", "car hire", "ferry"],
    "lodging": ["hotel", "two nights", "room booking", "guesthouse", "hotel stay"],
    "software": ["annual licence", "seat upgrade", "hosting", "api credits", "subscription"],
    "supplies": ["printer paper", "cables", "whiteboard pens", "desk lamp", "notebooks"],
}
CUR = {
    "USD": ["${a}", "{a} usd", "{a} dollars", "USD {a}"],
    "EUR": ["{a} eur", "EUR {a}", "{a} euros"],
    "GBP": ["{a} gbp", "GBP {a}", "{a} pounds"],
}
BILL = [" - bill to client", ", rebill client", " (client project)", " for the client"]
OWN = ["", "", " - internal", ", ours", " (overhead)"]
ON = "b br c cl d dr f g gr h j k l m n p pl r s sh st t th tr v w".split()
VO = "a e i o u ai ea oa oo".split()
CO = "l m n r s t ck nd rn st x".split()
TAIL = ["", "", " Cafe", " House", " Labs", " Works", " Supply", " Lines", " Inn", " Kitchen"]


def vendor(r):
    w = "".join(r.choice(ON) + r.choice(VO) for _ in range(r.choice([1, 1, 2]))) + r.choice(CO)
    return w.capitalize() + r.choice(TAIL)


def example(r):
    cat = r.choice(list(CATS)); cur = r.choices(list(CUR), [2, 1, 1])[0]
    v = vendor(r); cents = r.choice([r.randint(200, 9999), r.randint(10000, 250000)])
    amt = f"{cents // 100}.{cents % 100:02d}"
    bill = r.random() < 0.45
    money = r.choice(CUR[cur]).replace("{a}", amt)
    shown = v.lower() if r.random() < 0.35 else v
    what = r.choice(CATS[cat]); tail = r.choice(BILL if bill else OWN)
    memo = r.choice([
        f"{what} at {shown}, {money}{tail}", f"{money} {what} {shown}{tail}",
        f"{shown} {what} {money}{tail}", f"{what} {money} from {shown}{tail}",
        f"paid {shown} {money} for {what}{tail}",
    ])
    rec = {"vendor": v, "category": cat, "amount": float(amt), "currency": cur, "billable": bill}
    out = ('{"vendor":%s,"category":"%s","amount":%s,"currency":"%s","billable":%s}'
           % (json.dumps(v), cat, amt, cur, "true" if bill else "false"))
    return memo, out, rec
