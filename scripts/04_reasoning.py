"""This script builds facts from steps 02-03, let Gemini propose claims, keep only verified, agreed ones.
Outputs (reports/): reasoning_facts.json, reasoning_trace.json, reasoning_summary.txt, distill_traces.jsonl"""
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.reasoning import Gemini, reason, SYSTEM

PROC, REP = ROOT / "data" / "processed", ROOT / "reports"
BEST = "HGB_both"                              # model whose similarity results become facts
THRESHOLDS = [0.4, 0.5, 0.6]                   # similarity cut-offs, fixed in advance
TOP_IMP, TOP_GROUPED, TOP_CLUSTER = 8, 5, 5    # how many columns become facts


LIMITS = [
    "Permutation importance shows which columns the model uses, not what changes logD.",
    "Correlated columns can share credit; grouping near-copies reduces this but does not remove it.",
    "One dataset and fixed hyperparameters were used.",
    "The summary is checked for numbers and comparisons, not for the meaning of every sentence.",
] #written to appended to the summary. Not given to the LLM: the verifier can't check them.

facts = {}

def add(fid, value, about, subject=None):
    """One fact the LLM may cite. subject = the model or column it is about (used by the verifier)."""
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float):
        value = float(f"{value:.4g}")          # 4 significant digits, also for tiny importances
    facts[fid] = {"value": value, "about": about, **({"subject": subject} if subject else {})}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# --- 1. Accuracy (from step 03) ---
oof = pd.read_parquet(PROC / "oof.parquet")
Y = next((c for c in ("y", "logd", "y_true") if c in oof.columns), None)
PRED = next((c for c in ("pred", "y_pred") if c in oof.columns), None)
SIM = next((c for c in ("max_sim", "nn_sim") if c in oof.columns), None)
if None in (Y, PRED, SIM) or not {"split", "model", "seed"} <= set(oof.columns):
    sys.exit(f"oof.parquet columns not recognised: {list(oof.columns)}")

per_seed = oof.groupby(["split", "model", "seed"]).apply(lambda g: rmse(g[Y], g[PRED]))
by = per_seed.groupby(["split", "model"]).mean()
for (split, m), v in by.items():
    add(f"rmse.{split}.{m}", v, f"RMSE of {m} on {split} cross-validation folds, mean over seeds (lower is better)", m)
for m in by.index.get_level_values("model").unique():
    if ("scaffold", m) in by.index and ("random", m) in by.index:
        add(f"rmse_gap.{m}", by["scaffold", m] - by["random", m], f"scaffold RMSE minus random RMSE for {m}", m)
# to check if model A really better than B? (step 02)
for p in json.loads((REP / "pair_tests.json").read_text()):
    k, who = f"pair.{p['A']}_vs_{p['B']}", [p["A"], p["B"]]
    add(f"{k}.diff", p["diff"], f"scaffold RMSE of {p['A']} minus {p['B']} (negative = {p['A']} has lower error)", who)
    add(f"{k}.ci_low", p["lo"], f"lower end of the 95% bootstrap interval for that difference", who)
    add(f"{k}.ci_high", p["hi"], f"upper end of the 95% bootstrap interval for that difference", who)
# --- 2. Error vs similarity (from step 03) ---
s = oof[(oof.split == "scaffold") & (oof.model == BEST)]
for t in THRESHOLDS:
    keep = s[SIM] >= t
    if not keep.any() or keep.all():
        continue
    add(f"sim.{t}.coverage", keep.mean(),
        f"share of {BEST} scaffold-split predictions whose nearest training molecule has similarity of at least {t}", BEST)
    add(f"sim.{t}.rmse_kept", rmse(s[Y][keep], s[PRED][keep]), f"RMSE of {BEST} on molecules with similarity of at least {t}", BEST)
    add(f"sim.{t}.rmse_rest", rmse(s[Y][~keep], s[PRED][~keep]), f"RMSE of {BEST} on molecules with similarity below {t}", BEST)
# --- 3. Importance (from step 04) ---
imp = pd.read_csv(REP / "permutation_importance.csv", index_col=0).sort_values("RMSE_increase", ascending=False)
grp = pd.read_csv(REP / "permutation_importance_grouped.csv", index_col=0).sort_values("RMSE_increase", ascending=False)
v, gv = imp.RMSE_increase, grp.RMSE_increase
pos_total = v.clip(lower=0).sum()

add("imp.n_columns", len(v), "number of columns given to the model")
add("imp.n_le_0", int((v <= 0).sum()), "number of columns with zero or negative importance (shuffling them does not raise the error)")
add("imp.frac_le_0", (v <= 0).mean(), "share of columns with zero or negative importance")
add("imp.n_above_0.001", int((v > 0.001).sum()), "number of columns with importance above 0.001")
for k in (1, 2, 10):
    add(f"imp.share_top{k}", v.iloc[:k].clip(lower=0).sum() / pos_total, f"share of total positive importance held by the top {k} columns")
add("imp.top10_n_descriptors", int(imp.index[:10].str.startswith("d_").sum()),
    "how many of the top 10 columns are descriptors (the rest are fingerprint bits)")
for r, c in enumerate(imp.index[:TOP_IMP], 1):
    add(f"imp.{c}", v[c], f"permutation importance of {c}: rise in RMSE when it is shuffled, mean over folds", c)
    add(f"imp_sd.{c}", imp.fold_SD[c], f"SD of the importance of {c} across folds", c)
    add(f"rank.{c}", r, f"rank of {c} by importance (1 = most important)", c)
for r, c in enumerate(gv.index[:TOP_GROUPED], 1):
    add(f"grouped.{c}", gv[c], f"importance of {c} when each group of near-copy descriptors is reduced to one column", c)
    add(f"grouped_rank.{c}", r, f"rank of {c} in that grouped run (1 = most important)", c)

# --- 4. near-copy clusters (from step 04)
clusters = pd.read_csv(REP / "descriptor_clusters.csv", index_col=0)
add("cluster.n_descriptors", len(clusters), "number of descriptors before grouping near-copies")
add("cluster.n_groups", clusters.cluster.nunique(), "number of descriptor groups after grouping near-copies")
top_desc = [c for c in imp.index if c in clusters.index][:TOP_CLUSTER]
if not top_desc:
    print("warning: no top column found in descriptor_clusters.csv (check the column names match)")
for c in top_desc:
    cid, rep_c = clusters.at[c, "cluster"], clusters.at[c, "representative"]
    add(f"cluster.{c}.n_near_copies", int((clusters.cluster == cid).sum() - 1),
        f"number of other descriptors grouped with {c} as near-copies", c)
    if rep_c in gv.index:
        add(f"cluster.{c}.grouped_importance", gv[rep_c],
            f"importance of the group containing {c} (kept as {rep_c}) in the grouped run", c)

REP.mkdir(exist_ok=True)
(REP / "reasoning_facts.json").write_text(json.dumps(facts, indent=1))
print(f"{len(facts)} facts -> reports/reasoning_facts.json")

# --- 5. Reasoning (Gemini + verifier)
load_dotenv(ROOT / ".env")
key, model = os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
if not key:
    print("No GEMINI_API_KEY in .env: facts written, reasoning skipped.")
    sys.exit(0)

settings = yaml.safe_load(open(ROOT / "config.yaml"))["reasoning"]
res = reason(facts, Gemini(model, key), **settings)

# --- 6. Saving the summary and trace, appending clean runs to distill_traces.jsonl
summary = res["summary"]["text"] if res["summary"] else "(no finding was verified and agreed on by enough attempts)"
summary += "\n\nLimitations (written by hand, not generated):\n" + "\n".join("- " + l for l in LIMITS)
(REP / "reasoning_summary.txt").write_text(summary + "\n")
(REP / "reasoning_trace.json").write_text(
    json.dumps({"model": model, "settings": settings, "n_facts": len(facts), **res}, indent=1, default=str))
print("\n" + summary)
print(f"\nconsensus findings: {len(res['consensus'])}, single-attempt only: {len(res['single_attempt_only'])}")
if "fold_SD" in imp.columns:
        add(f"imp_sd.{c}", imp["fold_SD"][c], f"SD of the importance of {c} across folds", c)
if res["summary"] and res["summary"]["source"] == "writer":      # only fully clean runs become training data
    row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
           "system": SYSTEM, "facts": facts, "claims": res["consensus"], "summary": res["summary"]["text"]}
    with open(REP / "distill_traces.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("clean run appended to reports/distill_traces.jsonl")