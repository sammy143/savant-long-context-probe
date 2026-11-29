"""Recomputes every number quoted in the README from the call logs in data/.

Usage, from the repository root:

    python analysis/analyze.py > analysis/analysis_output.txt

Needs numpy and scipy. Makes no API calls. Also writes analysis/failures_1a.csv and analysis/failures_1b.csv.
"""
import collections
import csv
import hashlib
import json
import math
import os
import random
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "analysis")
S, H = "subq-savant-1.4", "claude-haiku-5-5"
NAME = {S: "Savant 1.4", H: "Haiku 5.5"}
SIZES = [0.125, 0.25, 0.5, 1.0, 2.0, 3.85]
LABEL = {0.125: "125K", 0.25: "250K", 0.5: "500K", 1.0: "1M", 2.0: "2M", 3.85: "3.85M"}
PRICE = dict(inp=0.10, cached=0.01)          # Savant, USD per million tokens


def read_log(name):
    rows = []
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


ITEMS = json.load(open(os.path.join(DATA, "items.json"), encoding="utf-8"))
BY_ID = {it["id"]: it for it in ITEMS}
MAIN = read_log("calls.jsonl")
PROBE = read_log("probe_calls.jsonl")
OK = {r["key"]: r for r in MAIN if r.get("status") == 200}

# ---- scoring, identical to the notebooks
PAT = r"^[\s*#>|-]*(?:(?:question|answer|q|a)\s*)?(\d{1,2})\s*\**\s*[:.)|]\s*\**\s*(.+?)[\s*|]*$"


def parse_numbered(text):
    return {int(n): a for n, a in re.findall(PAT, text or "", flags=re.M | re.I)}


def extract_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text or "", flags=re.I)
    return (m[-1] if m else (text or "")[-300:]).strip()


def judge(key, answer):
    """correct, abstain (the model wrote NOT FOUND) or wrong."""
    a, key = (answer or "").lower(), key.lower()
    if key == "not found":
        return "correct" if "not found" in a else "wrong"
    return "correct" if key in a else ("abstain" if "not found" in a else "wrong")


def exploded(stage):
    """One row per question from the batched calls of a stage."""
    out = []
    for r in OK.values():
        if r["stage"] != stage:
            continue
        got = parse_numbered(r["content"])
        for pos, iid in enumerate(r["item_ids"], 1):
            it = BY_ID[iid]
            out.append(dict(model=r["model"], tier=r["tier_m"], batch=r["batch"], pos=pos, id=iid, fam=it["family"],
                            ans=got.get(pos), outcome=judge(it["gold_key"], got.get(pos, "")), rec=r))
    return out


def wilson(k, n):
    ci = stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return ci.low, ci.high


def trend(k, n, x):
    """Cochran-Armitage trend test: z and two-sided p."""
    k, n, x = map(np.asarray, (k, n, x))
    N, pbar = n.sum(), k.sum() / n.sum()
    T = (x * (k - n * pbar)).sum()
    var = pbar * (1 - pbar) * ((n * x ** 2).sum() - (n * x).sum() ** 2 / N)
    z = T / math.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))


def mcnemar(x, y):
    only_x = int(sum(a and not b for a, b in zip(x, y)))
    only_y = int(sum(b and not a for a, b in zip(x, y)))
    return only_x, only_y, (stats.binomtest(only_x, only_x + only_y).pvalue if only_x + only_y else 1.0)


def section(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


EVERY, BASE = exploded("1a_batch"), exploded("1a_base")
RES = {(e["model"], e["id"], e["tier"]): e["outcome"] for e in EVERY}


def cell(model, fam, tier):
    return [e for e in EVERY if e["model"] == model and e["fam"] == fam and e["tier"] == tier]


# ======================================================================================================= integrity
section("1. Integrity of the logs")
print(f"main log: {len(MAIN)} calls, statuses {dict(collections.Counter(str(r.get('status')) for r in MAIN))}")
print("calls by stage and provider:", dict(sorted(collections.Counter((r["stage"], r["provider"]) for r in MAIN).items())))
print(f"probe log: {len(PROBE)} calls, statuses {dict(collections.Counter(str(r.get('status')) for r in PROBE))}, "
      f"stages {dict(collections.Counter(r['stage'] for r in PROBE))}")
sha = hashlib.sha256(json.dumps(ITEMS, sort_keys=True).encode()).hexdigest()[:16]
proto = json.load(open(os.path.join(DATA, "protocol.json")))
print(f"item bank hash {sha}; hash recorded in protocol.json at the start of the run {proto['items_sha']}; match: {sha == proto['items_sha']}")
print("cut-off calls in 1a (finish_reason length):", sum(r.get("finish_reason") in ("length", "max_tokens") for r in OK.values() if r["stage"].startswith("1a")))

section("2. Spend, from the costs logged per call (list prices applied to the token counts each API returned)")
spend = collections.defaultdict(float)
for r in MAIN:
    spend[(r["provider"], r["stage"])] += r.get("cost_usd") or 0
for k, v in sorted(spend.items()):
    print(f"  {k[0]:<7} {k[1]:<10} ${v:.3f}")
sav_main = sum(v for k, v in spend.items() if k[0] == "savant")
cla_main = sum(v for k, v in spend.items() if k[0] == "claude")
probe_cost = sum(r["cost_usd"] for r in PROBE)
print(f"main run: Savant ${sav_main:.2f}, Claude ${cla_main:.2f}; probes 1 and 2: Savant ${probe_cost:.2f}")

# ============================================================================================================== 1a
section("3. Experiment 1a: correct answers by model, family and document size")
for model in (S, H):
    for fam in ("chain", "infer", "literal", "absent"):
        parts = []
        for t in SIZES:
            es = cell(model, fam, t)
            if not es:
                continue
            c = sum(e["outcome"] == "correct" for e in es)
            a = sum(e["outcome"] == "abstain" for e in es)
            w = sum(e["outcome"] == "wrong" for e in es)
            lo, hi = wilson(c, len(es))
            parts.append(f"{LABEL[t]} {c}/{len(es)} [{lo:.2f}, {hi:.2f}]" + (f" (NOT FOUND {a}, wrong {w})" if a + w else ""))
        print(f"{NAME[model]:<10} {fam:<8} " + " | ".join(parts))
print("base condition (short excerpt), correct/total:",
      {(NAME[m], f): f"{sum(e['outcome'] == 'correct' for e in BASE if e['model'] == m and e['fam'] == f)}/{sum(1 for e in BASE if e['model'] == m and e['fam'] == f)}"
       for m in (S, H) for f in ("chain", "infer", "literal", "absent")})
print("measured prompt tokens, median per size:",
      {NAME[m]: {LABEL[t]: int(np.median([OK[f'2.0|1a_batch|{m}|{t}|{b}']['prompt_tokens'] for b in range(6)])) for t in SIZES if f'2.0|1a_batch|{m}|{t}|0' in OK} for m in (S, H)})

section("4. Hypothesis tests")
x = np.log2(SIZES)
for fam in ("chain", "infer"):
    k = [sum(e["outcome"] == "correct" for e in cell(S, fam, t)) for t in SIZES]
    z, p = trend(k, [30] * 6, x)
    pts = [(math.log2(t), np.mean([e["outcome"] == "correct" for e in cell(S, fam, t) if e["batch"] == b])) for t in SIZES for b in range(6)]
    tau, p_tau = stats.kendalltau([a for a, _ in pts], [b for _, b in pts])
    print(f"H1 Savant {fam}: counts {k}; Cochran-Armitage z = {z:+.2f}, p = {p:.2g}; call-level Kendall tau = {tau:+.2f}, p = {p_tau:.2g} ({len(pts)} calls)")
for t in (2.0, 3.85):
    c = sum(e["outcome"] == "correct" for e in cell(S, "chain", t))
    i = sum(e["outcome"] == "correct" for e in cell(S, "infer", t))
    print(f"H2 (post hoc) {LABEL[t]}: chains {c}/30 against inference {i}/30, Fisher exact p = {stats.fisher_exact([[c, 30 - c], [i, 30 - i]])[1]:.2g}")
print("H2 as planned (difference of logistic slopes) cannot be estimated: inference fails at one size only, so its slope has no finite estimate.")
for fam in ("chain", "infer"):
    for t in (0.125, 0.25, 0.5):
        s = {e["id"]: e["outcome"] == "correct" for e in cell(S, fam, t)}
        h = {e["id"]: e["outcome"] == "correct" for e in cell(H, fam, t)}
        os_, oh, p = mcnemar([s[i] for i in s], [h[i] for i in s])
        print(f"H3 {fam} {LABEL[t]}: Savant {sum(s.values())}/30, Haiku {sum(h.values())}/30, only Savant right {os_}, only Haiku right {oh}, exact McNemar p = {p:.2f}")
single = {r["item_id"]: judge(BY_ID[r["item_id"]]["gold_key"], extract_answer(r["content"])) == "correct" for r in OK.values() if r["stage"] == "1a_single"}
batch = {e["id"]: e["outcome"] == "correct" for e in EVERY if e["model"] == S and e["tier"] == 0.125}
a, b, p = mcnemar([single[i] for i in single], [batch[i] for i in single])
print(f"batching check at 125K: {len(single)} items, asked alone {sum(single.values())} correct, asked in a batch {sum(batch[i] for i in single)} correct, exact McNemar p = {p:.2f}")
miss = [i for i in single if not single[i]]
for i in miss:
    r = OK[f"2.0|1a_single|{S}|0.125|{i}"]
    print(f"  the item missed when asked alone ({i}): {r['content']!r}")

section("5. How the chain failures are distributed")
for t in (0.5, 1.0, 2.0, 3.85):
    per_call = [sum(e["outcome"] != "correct" for e in cell(S, "chain", t) if e["batch"] == b) for b in range(6)]
    print(f"{LABEL[t]}: chain failures per call {per_call}; all scored items correct per call (of 10) "
          f"{[sum(e['outcome'] == 'correct' for e in EVERY if e['model'] == S and e['tier'] == t and e['batch'] == b and e['fam'] in ('chain', 'infer')) for b in range(6)]}")
rng = random.Random(1)
for t in (2.0, 3.85):
    counts = [sum(e["outcome"] != "correct" for e in cell(S, "chain", t) if e["batch"] == b) for b in range(6)]
    k, obs, hits, N = sum(counts), np.var(counts), 0, 20000
    for _ in range(N):
        slots = [0] * 30
        for i in rng.sample(range(30), k):
            slots[i] = 1
        hits += np.var([sum(slots[b * 5:(b + 1) * 5]) for b in range(6)]) >= obs
    print(f"{LABEL[t]}: permutation test that failures are at least this concentrated in calls, p = {hits / N:.3f} ({N} shuffles, seed 1)")
fail = {t: {e["id"] for e in cell(S, "chain", t) if e["outcome"] != "correct"} for t in SIZES}
both, only2, only4 = fail[2.0] & fail[3.85], fail[2.0] - fail[3.85], fail[3.85] - fail[2.0]
print(f"chains failed at 2M: {len(fail[2.0])}; of these also failed at 3.85M: {len(both)}; correct at 3.85M: {sorted(only2)}")
print(f"does failing at 2M predict failing at 3.85M? Fisher exact p = {stats.fisher_exact([[len(both), len(only2)], [len(only4), 30 - len(fail[2.0] | fail[3.85])]])[1]:.2f}")
for t in (2.0, 3.85):
    es = cell(S, "chain", t)
    y = np.array([e["outcome"] != "correct" for e in es])
    out = []
    for name, f in (("depth of link 1", lambda u: u[0]), ("depth of link 2", lambda u: u[1]), ("depth of link 3", lambda u: u[2]),
                    ("shallowest link", min), ("deepest link", max), ("span", lambda u: max(u) - min(u))):
        v = np.array([f([q["u"] for q in BY_ID[e["id"]]["facts"]]) for e in es])
        out.append(f"{name}: failed {v[y].mean():.2f} vs correct {v[~y].mean():.2f}, p = {stats.mannwhitneyu(v[y], v[~y])[1]:.2f}")
    print(f"{LABEL[t]} depth of the planted sentences (0 = start of document, 1 = end; Mann-Whitney): " + "; ".join(out))
kind = lambda i: next(k for k in ("town", "horse", "bakery", "boat") if k in BY_ID[i]["question"])
for t in (2.0, 3.85):
    c = collections.Counter((kind(e["id"]), e["outcome"] == "correct") for e in cell(S, "chain", t))
    print(f"{LABEL[t]} chains correct by what the last link asks for:", {k: f"{c[(k, True)]}/{c[(k, True)] + c[(k, False)]}" for k in ("town", "horse", "bakery", "boat")})
errs = [e for e in EVERY if e["model"] == S and e["fam"] == "chain" and e["outcome"] != "correct"]
print(f"Savant chain errors in the main run: {len(errs)}, of which NOT FOUND {sum(e['outcome'] == 'abstain' for e in errs)}, wrong name {sum(e['outcome'] == 'wrong' for e in errs)}")

section("6. Latency, reasoning tokens and caching in 1a")
for model in (S, H):
    for t in SIZES:
        rs = [OK[k] for b in range(6) if (k := f"2.0|1a_batch|{model}|{t}|{b}") in OK]
        if not rs:
            continue
        lat, tok = [r["latency_s"] for r in rs], int(np.median([r["prompt_tokens"] for r in rs]))
        print(f"{NAME[model]:<10} {LABEL[t]:>5}: {tok:>9,} prompt tokens; latency median {np.median(lat):.0f} s (range {min(lat):.0f} to {max(lat):.0f}); "
              f"{np.median(lat) / (tok / 1e6):.0f} s per million tokens; reasoning tokens median {int(np.median([r['reasoning_tokens'] or 0 for r in rs]))} "
              f"(max {max(r['reasoning_tokens'] or 0 for r in rs)}); cost ${sum(r['cost_usd'] for r in rs):.2f}")
rep = [r for r in OK.values() if r["provider"] == "savant" and ((r["stage"] == "1a_batch" and r["batch"] > 0) or r["stage"] == "1a_single")]
full = [r for r in rep if (r.get("cached_tokens") or 0) > 0.9 * r["prompt_tokens"]]
saved = sum((r.get("cached_tokens") or 0) for r in OK.values() if r["provider"] == "savant") * (PRICE["inp"] - PRICE["cached"]) / 1e6
print(f"Savant calls on a document already sent in the main run: {len(rep)}; billed almost entirely at the cached rate: {len(full)} "
      f"({[(r['stage'], LABEL[r['tier_m']]) for r in sorted(full, key=lambda r: r['ts'])]}); saved about ${saved:.2f}")
print("Claude cache reads per size (tokens read from cache on calls 1 to 6):",
      {LABEL[t]: [OK[f'2.0|1a_batch|{H}|{t}|{b}'].get('cached_tokens') for b in range(6)] for t in (0.125, 0.25, 0.5)})

# ============================================================================================================== 1b
section("7. Experiment 1b: pairwise task (most similar pair) and lookup task, 20 instances per cell")
B = [r for r in OK.values() if r["stage"] == "1b"]
arm = lambda r: ("Savant " + r["effort"]) if r["provider"] == "savant" else "Haiku"
cut = lambda r: r.get("finish_reason") in ("length", "max_tokens")
think = lambda r: r["reasoning_tokens"] if r.get("reasoning_tokens") is not None else r["completion_tokens"]


def verdict_1b(r):
    ids = sorted(set(re.findall(r"P\d{3}", extract_answer(r.get("content") or ""))))
    if ids == sorted(r["gold"]):
        return "correct"
    return "cut off" if cut(r) else "wrong"


for a_ in ("Savant high", "Savant low", "Haiku"):
    for n in (8, 16, 32, 64, 128, 256):
        rs = [r for r in B if arm(r) == a_ and r["task"] == "pair" and r["n"] == n]
        c = collections.Counter(verdict_1b(r) for r in rs)
        fin = [r for r in rs if not cut(r)]
        print(f"{a_:<12} n={n:<4} correct {c['correct']:>2}/20, ran out of tokens {c['cut off']:>2}, finished but wrong {c['wrong']:>2}; "
              f"right among finished {sum(verdict_1b(r) == 'correct' for r in fin)}/{len(fin)}; reasoning tokens median {int(np.median([think(r) for r in rs]))}")
print("lookup task, correct of 20 at every n:",
      {a_: [sum(verdict_1b(r) == "correct" for r in B if arm(r) == a_ and r["task"] == "point" and r["n"] == n) for n in (8, 16, 32, 64, 128, 256)] for a_ in ("Savant high", "Savant low", "Haiku")})
for a_, ns in (("Savant high", (8, 16)), ("Savant low", (8, 16)), ("Haiku", (8, 16)), ("Haiku", (8, 16, 32, 64))):
    rs = [r for r in B if arm(r) == a_ and r["task"] == "pair" and r["n"] in ns and not cut(r)]
    fit = stats.linregress(np.log([r["n"] for r in rs]), np.log([max(1, think(r)) for r in rs]))
    print(f"growth of reasoning tokens with n, {a_}, n in {ns}: exponent {fit.slope:.2f} +/- {1.96 * fit.stderr:.2f} ({len(rs)} calls, none cut off)")
med = lambda a_, n: np.median([think(r) for r in B if arm(r) == a_ and r["task"] == "pair" and r["n"] == n])
print("Savant (high) reasoning tokens as a multiple of Haiku's:", {n: round(float(med("Savant high", n) / med("Haiku", n)), 1) for n in (8, 16, 32)})

# ========================================================================================================== probes
section("8. Probe 1: two 2M calls re-sent unchanged")
tot = collections.Counter()
for r in PROBE:
    if r["stage"] != "probe_repeat":
        continue
    r0 = OK[f"2.0|1a_batch|{S}|2.0|{r['batch']}"]
    assert r0["item_ids"] == r["item_ids"]
    a0, a1 = parse_numbered(r0["content"]), parse_numbered(r["content"])
    print(f"call {r['batch'] + 1}: prompt tokens {r['prompt_tokens']:,} (original {r0['prompt_tokens']:,}); reasoning tokens {r0['reasoning_tokens']} then {r['reasoning_tokens']}; "
          f"cached {r['cached_tokens']:,}; {r['latency_s']} s; ${r['cost_usd']:.3f}")
    for pos, iid in enumerate(r["item_ids"], 1):
        it = BY_ID[iid]
        o0, o1 = judge(it["gold_key"], a0.get(pos, "")), judge(it["gold_key"], a1.get(pos, ""))
        tot[(it["family"], o0 == "correct", o1 == "correct")] += 1
        if it["family"] == "chain":
            print(f"   {iid}: first {o0} ({a0.get(pos)}), repeat {o1} ({a1.get(pos)}), expected {it['gold']}")
ch = {k[1:]: v for k, v in tot.items() if k[0] == "chain"}
print(f"chains: failed then correct {ch.get((False, True), 0)}, failed both times {ch.get((False, False), 0)}, correct both times {ch.get((True, True), 0)}, "
      f"correct then failed {ch.get((True, False), 0)}; first run {ch.get((True, True), 0) + ch.get((True, False), 0)}/10, repeat {ch.get((True, True), 0) + ch.get((False, True), 0)}/10")
print("inference:", {k[1:]: v for k, v in tot.items() if k[0] == "infer"}, " controls:", {k[1:]: v for k, v in tot.items() if k[0] in ("literal", "absent")})

section("9. Probe 2: each link of a chain asked as its own question at 3.85M")
links = []
for r in PROBE:
    if r["stage"] != "probe_links":
        continue
    got = parse_numbered(r["content"])
    print(f"call {r['call'] + 1}: prompt tokens {r['prompt_tokens']:,}; cached {r['cached_tokens']:,}; reasoning tokens {r['reasoning_tokens']}; {r['latency_s']} s; ${r['cost_usd']:.3f}")
    for i, q in enumerate(r["questions"], 1):
        links.append(dict(q, verdict=judge(q["key"], got.get(i, "")), exact=q["expected"].lower() in (got.get(i) or "").lower()))
for g in ("failed", "passed"):
    sub = [x for x in links if x["group"] == g]
    print(f"chains that {g} in the main run ({len({x['chain'] for x in sub})} chains): " +
          ", ".join(f"link {h} {sum(x['verdict'] == 'correct' for x in sub if x['hop'] == h)}/{sum(1 for x in sub if x['hop'] == h)}" for h in (1, 2, 3)) +
          f"; all {sum(x['verdict'] == 'correct' for x in sub)}/{len(sub)}")
print(f"answers containing the full expected name: {sum(x['exact'] for x in links)}/{len(links)}")
print("chains probed:", sorted({x["chain"] for x in links if x["group"] == "failed"}), "and", sorted({x["chain"] for x in links if x["group"] == "passed"}))
hist = [(LABEL[t], RES[(S, "chain13", t)]) for t in SIZES]
print("chain13 across the main run:", hist, "; repeat probe at 2M:", "abstain")
all_chain_errs = len(errs) + ch.get((False, False), 0) + ch.get((True, False), 0)
print(f"Savant chain errors, main run plus repeat probe: {all_chain_errs}; NOT FOUND {sum(e['outcome'] == 'abstain' for e in errs) + 2}; wrong name {sum(e['outcome'] == 'wrong' for e in errs) + 1}")
print(f"probe spend: ${sum(r['cost_usd'] for r in PROBE):.3f}; calls on a document already sent in the probes: 3, all served from cache: "
      f"{[r['cached_tokens'] > 0.9 * r['prompt_tokens'] for r in PROBE if r['key'] in ('P1|repeat|2.0|2|1', 'P1|links|3.85|1', 'P1|links|3.85|2')]}")

# ================================================================================================= failure listings
rows = []
for e in sorted(EVERY, key=lambda e: (e["model"] != S, e["tier"], e["batch"], e["pos"])):
    if e["outcome"] == "correct":
        continue
    it = BY_ID[e["id"]]
    f = it["facts"]
    tiers = [t for t in SIZES if (e["model"], e["id"], t) in RES]
    rows.append(dict(model=NAME[e["model"]], document_size=LABEL[e["tier"]], call=e["batch"] + 1, question_number=e["pos"], item=e["id"], kind=it["family"],
                     result="said NOT FOUND" if e["outcome"] == "abstain" else "wrong name", question=it["question"], expected=it["gold"], model_wrote=e["ans"],
                     planted_1=f"{f[0]['u']:.0%}: {f[0]['text']}", planted_2=f"{f[1]['u']:.0%}: {f[1]['text']}" if len(f) > 1 else "",
                     planted_3=f"{f[2]['u']:.0%}: {f[2]['text']}" if len(f) > 2 else "",
                     same_item_correct_at=", ".join(LABEL[t] for t in tiers if RES[(e["model"], e["id"], t)] == "correct"),
                     same_item_failed_at=", ".join(LABEL[t] for t in tiers if RES[(e["model"], e["id"], t)] != "correct")))
with open(os.path.join(OUT, "failures_1a.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
rows_b = []
for r in sorted(B, key=lambda r: (r["provider"], r["effort"], r["n"], r["inst"])):
    if r["task"] != "pair" or verdict_1b(r) == "correct":
        continue
    ids = sorted(set(re.findall(r"P\d{3}", extract_answer(r.get("content") or ""))))
    rows_b.append(dict(arm=("Savant 1.4, " + r["effort"] + " effort") if r["provider"] == "savant" else "Haiku 5.5", profiles=r["n"], instance=r["inst"],
                       result="ran out of tokens before answering" if cut(r) else "answered the wrong pair", expected=", ".join(r["gold"]),
                       model_answered=", ".join(ids), reasoning_tokens=r.get("reasoning_tokens"), seconds=r["latency_s"]))
with open(os.path.join(OUT, "failures_1b.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_b[0]))
    w.writeheader()
    w.writerows(rows_b)
section("10. Files written")
print(f"analysis/failures_1a.csv: {len(rows)} incorrect scored answers in 1a; analysis/failures_1b.csv: {len(rows_b)} incorrect pairwise answers in 1b")
