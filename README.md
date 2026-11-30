# Predicting lipophilicity (logD) from molecular structure

This primarily a machine-learning project on a chemistry dataset. A model reads a molecule's structure and predicts the lipophilicity ( at**logD at pH 7.4**) from its structure. I wanted to answer three ML questions:
1. How well do models do on **chemical families they have never seen** (scaffold split vs random split)?
2. Does error grow for molecules **unlike the training data**?
3. Which input columns does the best model **rely on** (permutation importance)?
A final step lets an LLM summarise the results, but **every claim it makes is checked in code** against the computed numbers.

I'm an ML student, not a chemist. I explain the chemistry terms as I understood them while building this; corrections are welcome.

**Attention!** This is not ful XAI, there is No SHAP, LIME or counterfactuals; nothing says why *this* molecule got *this* value. It is my first attempt for **global, light** explanation of individual predictions and highlighting Permutation importance by how much a column is used, not whether higher values raise or lower logD.

---
## 0. Quick start

### 1. Environment

I ran everything in a plain virtual environment with **Python 3.14** on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt python-dotenv google-genai
```

Key pinned versions (`requirements.txt`): `rdkit==2026.9.1`, `scikit-learn==1.9.1`.

If `pip install rdkit` fails on your system, use conda for RDKit and pip for the rest:
```bash
conda create -n logd python=3.12 -y && conda activate logd
conda install -c conda-forge rdkit=2026.09.1 -y
grep -v -E "^(rdkit|appnope|torch)" requirements.txt > requirements_pip.txt
pip install -r requirements_pip.txt python-dotenv google-genai
```
### 2. Run
```bash
python scripts/run_all.py # runs only the steps whose output is missing
python scripts/run_all.py --force 04_reasoning # rerun one step
python scripts/run_all.py --force all          # rerun everything 
```

%%Steps 00–03 need no API key. Without a key, step 04 writes `reports/reasoning_facts.json` and stops.%%

### 3. The LLM step (optional): Gemini by default

The reasoning layer was built and tested with **Google Gemini** through the `google-genai` package. Create a `.env` file in the project root (it is in `.gitignore`):

```ini
GEMINI_API_KEY=your-key-here            # free key: https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-3.5-flash-lite      # the model I used; any Gemini model name works
```

If `GEMINI_MODEL` is missing, the script falls back to `gemini-2.5-flash-lite`. Free-tier keys have request limits; a run makes at most about `n_samples × 2 + 3` calls (`config.yaml → reasoning`).

**Using a different LLM.** Only one class talks to the API: `Gemini` in `src/reasoning.py`. Everything else (verifier, voting, writer) is provider-independent. To switch:

1. Write a class with the same method and return value:
   ```python
   class MyLLM:
       def ask(self, system, prompt, temperature, top_p=0.95, json_mode=True, logprobs=False):
           text = ...            # call your provider (OpenAI, a local model, a plain HTTP request, ...)
           return text, None     # second value = average log-probability, or None
   ```
2. In `scripts/04_reasoning.py`, replace `Gemini(model, key)` with `MyLLM(...)` and load your own key from `.env`.
- If your provider has no JSON mode, that's fine: `parse()` extracts the JSON from plain text. 
- If you prefer no SDK at all, the same `ask()` can be written with Python's built-in `urllib` against the provider's REST endpoint.

### Repository layout

```
.
├── config.yaml          # every setting in one place
├── .env                 # API key (not committed)
├── requirements.txt
├── data/
│   ├── raw/             # Lipophilicity.csv
│   └── processed/       # molecules.parquet, features.parquet, oof.parquet
├── reports/             # pair_tests.json, permutation_importance*.csv, descriptor_clusters.csv,
│                        # reasoning_facts.json, reasoning_trace.json, reasoning_summary.txt, distill_traces.jsonl
├── scripts/             # 00–04 numbered steps + run_all.py
└── src/                 # data, features, scaffold, models, validate, reasoning

```

### Pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 0 | `00_download.py` | Downloads the CSV, checks its MD5 | `data/raw/Lipophilicity.csv` |
| 1 | `01_build_data.py` | Cleans molecules, merges duplicates, adds scaffolds, builds features | `molecules.parquet`, `features.parquet` |
| 2 | `02_cv_ladder.py` | CV ladder on random and scaffold folds, paired bootstrap, error vs similarity | `oof.parquet`, `reports/pair_tests.json` |
| 3 | `03_analysis_interp.py` | Permutation importance, near-copy grouping, grouped rerun | `reports/permutation_importance*.csv`, `descriptor_clusters.csv` |
| 4 | `04_reasoning.py` | Builds facts, LLM proposes claims, code verifies, refines, votes, writes summary | `reports/reasoning_*.json`, `reasoning_summary.txt`, `distill_traces.jsonl` |

## 1. The problem in plain terms

| Term | Meaning (as I use it here) |
|---|---|
| **logD (pH 7.4)** | The target `y`. How a compound splits between octanol (oily) and water at pH 7.4. Higher = more oil-loving. It matters in drug design because it affects absorption and distribution. |
| **SMILES** | A molecule written as text, e.g. `CC(=O)O` (acetic acid). |
| **RDKit** | Open-source library that reads SMILES and computes features. |
| **Descriptors** (`d_*`) | 207 numbers per molecule (weight, polar surface area, group counts, a calculated logP, …). |
| **Morgan fingerprint** (`fp_*`) | 1,024 bits; each says whether some small substructure (radius 2) is present. Different substructures can share a bit. |
| **Jaccard / Tanimoto similarity** | Overlap of two fingerprints: shared bits ÷ bits in either. 1 = identical, 0 = nothing shared. |
| **Murcko scaffold** | The ring system of a molecule with side chains removed: its "family". |
| **Scaffold split** | Each family goes entirely into one fold, so test molecules come from families the model never saw. This is closer to real use (new chemistry) than a random split. |
## 2. Data

*Lipophilicity* from MoleculeNet / DeepChem: 4,200 compounds measured by AstraZeneca (ChEMBL). After cleaning: **4,102 unique molecules**, 2,408 scaffolds, logD from −1.5 to 4.5 (SD 1.20).

| Decision | Choice | Why (ML view) |
|---|---|---|
| Salts | Keep the largest fragment | The counter-ion isn't the compound being measured |
| Duplicates and stereoisomers | Merge, average logD | The features can't tell them apart; keeping both would leak test molecules into training |
| Descriptors | Values with \|x\| > 1e6 → NaN; drop constant columns | Avoid broken scaling; trees handle NaN, Ridge/MLP get an imputer |
| Features | 207 descriptors + 1,024 bits = **1,231 columns** | |

## 3. Models ("the ladder")

Each rung changes one thing, so comparisons are interpretable. Hyperparameters are fixed in `config.yaml`; only Ridge's alpha is tuned (inside each training fold).

| Model | Features | Question |
|---|---|---|
| `B0_mean` | none | Error with no information (the floor) |
| `B1_ridge_desc` | descriptors | Is a linear model enough? |
| `B2_knn_fp` | fingerprint | Does "copy the 5 most similar molecules" work? |
| `HGB_desc` / `HGB_fp` / `HGB_both` | desc / fp / both | Which representation carries the signal? (same settings) |
| `MLP_both` | both | Does a small neural net beat trees on ~4,000 molecules? |

**Evaluation:** 5-fold CV × 3 seeds, random and scaffold splits. Every molecule gets one out-of-fold prediction per model (`oof.parquet`). "Is A better than B?" is tested with a **paired bootstrap over scaffold families** (2,000 resamples, 95% CI).
## 4. Results (RMSE in logD units, scaffold split unless stated)

| Model | Random | Scaffold | Gap | R² (scaffold) |
|---|---:|---:|---:|---:|
| B0_mean | 1.201 | 1.201 | 0.001 | 0.00 |
| B1_ridge_desc | 0.817 | 0.865 | 0.048 | 0.48 |
| B2_knn_fp | 0.924 | 1.006 | 0.082 | 0.30 |
| HGB_desc | 0.645 | 0.707 | 0.062 | 0.65 |
| HGB_fp | 0.800 | 0.866 | 0.066 | 0.48 |
| **HGB_both** | **0.624** | **0.685** | 0.060 | 0.67 |
| MLP_both | 0.639 | 0.699 | 0.059 | 0.66 |

| Is A better than B? | RMSE(A) − RMSE(B) | 95% CI | Reading |
|---|---:|---|---|
| HGB_both vs HGB_desc | −0.022 | [−0.029, −0.015] | Fingerprint adds a little |
| HGB_fp vs HGB_desc | +0.159 | [0.136, 0.182] | Descriptors carry most of the signal |
| HGB_desc vs B1_ridge_desc | −0.158 | [−0.206, −0.116] | Trees beat a linear model |
| HGB_fp vs B2_knn_fp | −0.140 | [−0.161, −0.117] | Learned trees beat copying neighbours |
| MLP_both vs HGB_both | +0.014 | [−0.004, 0.033] | **Tied** |
**Takeaways**
- Unseen families cost about **+0.06 RMSE** for most models: a real but modest penalty.
- **HGB_both and MLP_both are statistically tied** (~0.69–0.70); both clearly beat the linear and  nearest-neighbour baselines.
- **Error grows for unfamiliar molecules** (HGB_both). This is an analysis only; the model does not refuse anything:

| Keep molecules with similarity ≥ t | Coverage | RMSE kept | RMSE rest |
|---:|---:|---:|---:|
| 0.4 | 76.8% | 0.613 | 0.882 |
| **0.5** | **61.4%** | **0.580** | **0.824** |
| 0.6 | 46.3% | 0.545 | 0.785 |

Median nearest-neighbour similarity is 0.69 (random folds) vs 0.58 (scaffold folds). That may be why the scaffold penalty is small (similar molecules still exist across families), but I have not tested this.
## 5. Light explainability: permutation importance

For each scaffold fold, `HGB_both` is trained, then one column at a time is shuffled in the **test**
fold and the rise in RMSE is recorded (mean over folds, plus SD across folds). Correlated descriptors can split credit, so descriptors are grouped by correlation (Ward clustering on 1 − |Spearman|, cut 0.5): **207 descriptors → 115 groups**, and the model is rerun with one column per group.

| Rank | Column | Importance (fold SD) | After grouping |
|---:|---|---:|---:|
| 1 | `d_MolLogP` | 0.452 (0.054) | 0.443 |
| 2 | `d_fr_COO` | 0.322 (0.073) | 0.324 |
| 3 | `d_VSA_EState5` | 0.017 (0.008) | 0.018 |
| 4 | `d_PEOE_VSA13` | 0.013 (0.004) | 0.013 |
| 5 | `fp_284` | 0.011 (0.006) | 0.012 |

- The top 2 columns hold **73%** of total positive importance; the top 10 hold 80%.
- 614 of 1,231 columns (49.9%) have importance ≤ 0; only 75 are above 0.001.
- 9 of the top 10 are descriptors, consistent with the ladder.
- Grouping barely changes the top two, so near-copies were not hiding their importance.
## 6. Reasoning layer: an LLM whose claims are checked

The LLM never sees molecules or models, only `reasoning_facts.json`: 99 numbers built by code from the
steps above (RMSEs, pair tests, similarity results, importances, groups), each with a short description.
1. **Sample:** Gemini answers 5 times (temperature 0.8). Each claim must cite the facts it uses.
2. **Verify (code):** each claim is checked; reward = verified findings ÷ max(claims, 4).
3. **Refine:** failed claims go back with the verifier's error list, once.
4. **Vote:** a finding is kept only if at least half of the working attempts found it.
5. **Write:** a summary is written from the kept findings only, then checked again; if it fails, the verified claims are used as bullets instead.

| Checked by code | Not checked |
|---|---|
| Every number: value, sign, precision | Whether a word like "weaker" matches the direction of its comparison |
| Every comparison (`>`, `<`, `~`) | The overall meaning of a sentence |
| Superlatives and "all" need full comparisons | Anything chemical (column names are treated as labels) |
| The claim depends on the data (fails when facts are shuffled) | |
| No causal wording ("causes", "drives", "explains", …) | |

**Output from my run** (`reports/reasoning_summary.txt`, unedited; 5/5 attempts fully verified, 5 findings agreed):

```
For HGB_both, the model achieved an RMSE of 0.6846 on scaffold cross-validation folds and had a prediction RMSE of 0.5453 for training molecule similarities of 0.6 or greater, compared to 0.785 for similarities below 0.6. Meanwhile, grouping near-copy descriptors changed the total number of descriptor groups from 207 to 115, and the top 2 columns held 72.56% of the total positive importance, exceeding the 42.4% held by the top 1 column.

* The RMSE of 0.6846 for HGB_both on scaffold cross-validation folds was lower than the RMSE of 0.707 for HGB_desc and 0.866 for HGB_fp.
* For HGB_both, the RMSE on predictions with a training molecule similarity of 0.6 or greater was 0.5453.
* The RMSE for HGB_both on molecules with a training molecule similarity below 0.6 was 0.785.
* Grouping near-copy descriptors changed the total number of descriptor groups from 207 to 115.
* The top 2 columns held 72.56% of the total positive importance, exceeding the 42.4% held by the top 1 column.
* The permutation importance of d_MolLogP was 0.452 with a standard deviation across folds of 0.05384, and its rank by importance was 1.
```

Clean runs are also appended to `reports/distill_traces.jsonl` in a format that could be used to train a smaller model later; no model is trained here.
## 7. Limitations

- One dataset, fixed hyperparameters, no per-molecule explanations.
- Permutation importance shows what the model uses, not what changes logD.
- The similarity analysis is offline; no prediction is actually refused.
- The LLM summary is checked for numbers and comparisons, not for full meaning, and chooses *which* findings to report.
## 10. Credit and licence

- Data: *Lipophilicity*, MoleculeNet (Wu et al., 2018, *Chemical Science*), via DeepChem; measurements by
  AstraZeneca, ChEMBL (CHEMBL3301361).
- Tools: RDKit, scikit-learn, pandas, SciPy, Google Gemini API.
- Code: MIT licence.

