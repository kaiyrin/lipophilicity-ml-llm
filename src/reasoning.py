"""Verifiable reasoning layer: an LLM reasons over computed facts; code checks every claim.
Pipeline: sample N attempts (temperature / top-p) -> verify each claim against the facts
(verifiable reward) -> self-refine failed claims with the verifier's report -> keep claims most
attempts agree on (self-consistency) -> write prose from verified claims only."""
import json, math, re
from collections import defaultdict

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?!\w)") # digits glued to names (fp_123, top10) are not numbers
CAUSAL = re.compile(r"\b(cause[sd]?|causing|because|due to|leads? to|results? in)\b", re.I)
OPS = {">": lambda a, b: a > b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b,
       "<=": lambda a, b: a <= b, "~": lambda a, b: math.isclose(a, b, rel_tol=0.05)}
QUAL = re.compile(r"\b(?:dominat\w*|most|least|largest|smallest|highest|lowest|best|worst|better|worse|higher"
                  r"|lower|outperform\w*|beats?|exceeds?|stronger|weaker|mainly|major|minor|barely|negligible"
                  r"|strongly|weakly|clearly|much)\b", re.I)
FLIP = {">": "<", "<": ">", ">=": "<=", "<=": ">=", "~": "~"}
MIN_CLAIMS = 4 # one safe claim can't earn full reward


SYSTEM = f"""You reason about the results of a machine-learning experiment. You receive FACTS: a JSON
object mapping fact_id -> {"value", "about", "optional 'subject'"}). Think step by step about what the facts
show together: patterns, comparisons, what is strong or weak, and what the facts cannot tell you.
Rules:
- Every claim must cite the facts it rests on in "checks". Use {"fact": id, "value": number} to quote
  a number, and {"compare": [id_a, op, id_b_or_number]} with op in > < >= <= ~.
- Any number in a claim's text must equal a value you cite (0.73 may be written as 73%). Write numbers
  with at least two significant digits and keep the minus sign on negative values.
- Words that rank or judge (dominates, most, higher, better, negligible, ...) need a "compare" check.
- Only name a model or column if you cite a fact about it.
- A claim must depend on the data: it should become false if the numbers were different.
- Use only fact ids that exist. Do not invent facts, units or context.
- Column names are labels: you may repeat the "about" text but must not add meaning to it.
- No causal claims: a model using a feature does not mean the feature causes, drives or explains anything.
- Give at least 4 distinct findings.
Return JSON: {"reasoning": "<short notes>", "claims": [{"text": "...", "checks": [...]}]}"""

WRITER = """Write a short plain-English summary (one paragraph, then up to six bullet points) using ONLY
the verified claims below. Do not add numbers, facts, interpretations, or ranking/judging words that are
not in them."""

# Verifiers (the "reward")
def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _close(x, f, decimals=None):
    """x matches f if it is within 5% of f and, when written in text, is f rounded to the written precision."""
    tol = 0.05 * abs(f)
    if decimals is not None:
        tol = min(tol, 0.5 * 10 ** -decimals)
    return abs(x - f) <= tol + 1e-12


def _read(tok):
    """'0.45' -> (0.45, 2); '73%' -> (0.73, 2); '-0.002' -> (-0.002, 3)."""
    pct = tok.endswith("%")
    s = tok.rstrip("%")
    d = len(s.split(".")[1]) if "." in s else 0
    return (float(s) / 100, d + 2) if pct else (float(s), d)

def _operand(x, facts):
    """A comparison side: a numeric fact id or a plain number; None if neither."""
    if _is_num(x):
        return x
    if isinstance(x, str) and x in facts and _is_num(facts[x]["value"]):
        return facts[x]["value"]
    return None


def verify_claim(claim, facts):
    """Return a list of errors; an empty list means the claim is verified."""
    if not isinstance(claim, dict):
        return ["claim is not an object"]
    checks = claim.get("checks")
    if not isinstance(checks, list) or not checks:
        return ["cites no facts"]
    errs, cited, cited_vals, n_compares = [], [], [], 0
    for c in checks:
        if not isinstance(c, dict):
            errs.append(f"bad check {c!r}"); continue
        if "fact" in c:
            fid = c["fact"]
            if not isinstance(fid, str) or fid not in facts:
                errs.append(f"unknown fact {fid!r}"); continue
            fv, q = facts[fid]["value"], c.get("value")
            if q is not None and not (_is_num(q) and _is_num(fv) and _close(q, fv)):
                errs.append(f"{fid}: quoted {q!r}, actual {fv!r}"); continue
            cited.append(fid)
            if _is_num(fv):
                cited_vals.append(fv)
        elif "compare" in c:
            cmp = c["compare"]
            ok = isinstance(cmp, list) and len(cmp) == 3 and isinstance(cmp[1], str) and cmp[1] in OPS
            a, op, b = cmp if ok else (None, None, None)
            va, vb = _operand(a, facts), _operand(b, facts)
            if not ok or not isinstance(a, str) or va is None or vb is None:
                errs.append(f"bad comparison {cmp!r}"); continue
            if a == b:
                errs.append(f"compares {a} with itself"); continue
            if not OPS[op](va, vb):
                errs.append(f"comparison false: {a}={va} {op} {b}={vb}")
            n_compares += 1
            cited_vals += [va, vb]
            cited += [x for x in (a, b) if isinstance(x, str)]
        else:
            errs.append(f"unknown check type {c!r}")
    text = claim.get("text")
    if not isinstance(text, str):
        return errs + ["text is not a string"]
    allowed = set(NUM.findall(" ".join(facts[f]["about"] for f in cited)))    # labels like "top 10"
    for tok in NUM.findall(text):
        if tok in allowed:
            continue
        x, d = _read(tok)
        if not any(_close(x, v, d) for v in cited_vals):
            errs.append(f"number {tok} in the text is not a cited value")
    if CAUSAL.search(text):
        errs.append("causal wording")
    if QUAL.search(text) and not n_compares:
        errs.append(f"qualitative word {QUAL.search(text).group()!r} needs a comparison check")
    cited_subjects = {facts[f].get("subject") for f in cited}
    for s in {v.get("subject") for v in facts.values()} - cited_subjects - {None}:
        if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text):
            errs.append(f"mentions {s} but cites no fact about it")
    return errs


def informative(claim, facts, n=20, seed=0):
    """A claim is informative if it fails on at least one shuffle of the numeric fact values."""
    rng = random.Random(seed)
    ids = [k for k, v in facts.items() if _is_num(v["value"])]
    for _ in range(n):
        vals = [facts[k]["value"] for k in ids]
        rng.shuffle(vals)
        fake = {**facts, **{k: dict(facts[k], value=v) for k, v in zip(ids, vals)}}
        if verify_claim(claim, fake):
            return True
    return False


def verify(answer, facts):
    claims = answer.get("claims", []) if isinstance(answer, dict) else []
    claims = claims if isinstance(claims, list) else []
    report = []
    for c in claims:
        errs = verify_claim(c, facts)
        if not errs and not informative(c, facts):
            errs = ["uninformative: passes whatever the data say"]
        report.append({"text": str(c.get("text", "")) if isinstance(c, dict) else str(c), "errors": errs})
    ok = {signature(c) for c, r in zip(claims, report) if not r["errors"]}
    n_bad = sum(bool(r["errors"]) for r in report)
    return {"n_claims": len(claims), "n_ok": len(ok), "n_bad": n_bad,
            "reward": len(ok) / max(len(claims), MIN_CLAIMS), "claims": report}


def _canon(a, op, b):
    """[b, '<', a] and [a, '>', b] are the same comparison."""
    return (b, FLIP[op], a) if isinstance(b, str) and b < a else (a, op, b)


def signature(claim):
    """What a claim rests on; used to match the same finding across attempts."""
    sig = set()
    for c in claim.get("checks", []):
        if isinstance(c, dict) and "fact" in c:
            sig.add(c["fact"])
        elif isinstance(c, dict) and "compare" in c:
            sig.add(_canon(*c["compare"]))
    return frozenset(sig)


def write_summary(claims, ask, retries=2):
    """Prose from verified claims; re-checked, rewritten on failure, bullet fallback if it keeps failing."""
    allowed = {t for c in claims for t in NUM.findall(c)}
    qual_ok = {w.lower() for c in claims for w in QUAL.findall(c)}
    prompt = json.dumps(claims, indent=1)
    for i in range(retries + 1):
        text, _ = ask(WRITER, prompt, temperature=0.0, top_p=1.0, json_mode=False)
        bad = [f"number {t} is not in the claims" for t in sorted(set(NUM.findall(text)) - allowed)]
        bad += [f"word {w!r} is not in the claims" for w in sorted({w.lower() for w in QUAL.findall(text)} - qual_ok)]
        bad += ["causal wording"] if CAUSAL.search(text) else []
        if text and not bad:
            return {"text": text, "source": "writer", "rewrites": i}
        prompt = (json.dumps(claims, indent=1) + "\n\nYOUR PREVIOUS SUMMARY FAILED THESE CHECKS:\n"
                  + json.dumps(bad) + "\n\nPREVIOUS SUMMARY:\n" + text)
    return {"text": "\n".join("- " + c for c in claims), "source": "fallback: verified claims", "rewrites": retries}


def parse(text):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S)
        try:
            return json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            return {}


# LLM client running
class Gemini:
    def __init__(self, model, api_key):
        from google import genai
        from google.genai import types
        self.client, self.types, self.model = genai.Client(api_key=api_key), types, model

    def ask(self, system, prompt, temperature, top_p=0.95, json_mode=True, logprobs=False):
        """Returns (text, average log-probability or None)."""
        kw = dict(system_instruction=system, temperature=temperature, top_p=top_p, max_output_tokens=2048)
        if json_mode:
            kw["response_mime_type"] = "application/json"
        if logprobs:
            kw["response_logprobs"] = True
        try:
            r = self.client.models.generate_content(model=self.model, contents=prompt,
                                                    config=self.types.GenerateContentConfig(**kw))
        except Exception:
            if not logprobs:
                raise
            kw.pop("response_logprobs")                       # not every model supports logprobs
            r = self.client.models.generate_content(model=self.model, contents=prompt,
                                                    config=self.types.GenerateContentConfig(**kw))
        cand = r.candidates[0] if r.candidates else None
        return r.text or "", getattr(cand, "avg_logprobs", None)


# The reasoning loop
def reason(facts, llm, n_samples=5, temperature=0.8, top_p=0.95, refine_rounds=1, log=print):
    prompt = "FACTS:\n" + json.dumps(facts, indent=1)
    cands = []
    def ask(*a, **k):                                   # one failed API call should not stop the run
        try:
            return llm.ask(*a, **k)
        except Exception as e:
            log(f"LLM call failed: {type(e).__name__}: {e}")
            return "", None
    for i in range(n_samples):
        text, lp = llm.ask(SYSTEM, prompt, temperature, top_p, logprobs=True)
        ans = parse(text)
        rep = verify(ans, facts)
        history = [{"round": 0, "answer": ans, "verify": rep}]
        for k in range(refine_rounds):                                    # self-refinement
            if rep["n_claims"] and rep["n_ok"] == rep["n_claims"]:
                break
            if rep["n_claims"] and rep["n_bad"] == 0:
                break
            fix = (f"{prompt}\n\nPREVIOUS ANSWER:\n{json.dumps(ans)}\n\n"
                   f"VERIFIER REPORT:\n{json.dumps(rep['claims'], indent=1)}")
            text2, _ = llm.ask(SYSTEM + "\n\n" + REFINE, fix, temperature=0.2, top_p=top_p)
            ans2 = parse(text2)
            rep2 = verify(ans2, facts)
            history.append({"round": k + 1, "answer": ans2, "verify": rep2})
            if (rep2["n_ok"], -rep2["n_bad"]) >= (rep["n_ok"], -rep["n_bad"]):   # more findings, then fewer errors
                ans, rep, lp = ans2, rep2, None      # the round-0 logprob doesn't describe the refined text
        log(f"attempt {i}: {rep['n_ok']}/{rep['n_claims']} claims verified (reward {rep['reward']:.2f})"
            + (f", avg logprob {lp:.3f}" if lp is not None else ""))
        cands.append({"answer": ans, "verify": rep, "avg_logprob": lp, "history": history})

    # self-consistency: a verified claim survives if most attempts support the same facts
    votes, example = defaultdict(int), {}
    for c in cands:
        seen = set()
        claims = c["answer"].get("claims", []) if isinstance(c["answer"], dict) else []
        for claim, r in zip(claims, c["verify"]["claims"]):
            if r["errors"]:
                continue
            s = signature(claim)
            if s and s not in seen:
                seen.add(s); votes[s] += 1; example.setdefault(s, claim)
    need = math.ceil(n_samples / 2)
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    consensus = [dict(example[s], support=f"{v}/{n_samples}") for s, v in ranked if v >= need]
    single = [dict(example[s], support=f"{v}/{n_samples}") for s, v in ranked if v < need]

    # best single attempt (reward, then #verified, then logprob as tie-breaker)
    best = max(range(len(cands)), key=lambda j: (cands[j]["verify"]["n_ok"], -cands[j]["verify"]["n_bad"],
                                                 -math.inf if cands[j]["avg_logprob"] is None
                                                 else cands[j]["avg_logprob"]))
    summary = None
    if consensus:                                                         # writer sees verified claims only
        text, _ = llm.ask(WRITER, json.dumps([{"text": c["text"], "support": c["support"]} for c in consensus],
                                             indent=1), temperature=0.0, top_p=1.0, json_mode=False)
        allowed = {t for c in consensus for t in NUM.findall(c["text"])}
        summary = write_summary([c["text"] for c in consensus], ask) if consensus else None
    return {"candidates": cands, "best_attempt": best, "consensus": consensus,
            "single_attempt_only": single, "summary": summary}