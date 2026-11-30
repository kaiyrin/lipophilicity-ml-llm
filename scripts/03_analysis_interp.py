"""Which columns does HGB_both rely on? On held-out scaffold folds: single-column permutation importance,
and joint permutation of strict groups of correlated descriptors (same fitted model, no retraining)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.inspection import permutation_importance
from src.config import load_config
from src.scaffold import scaffold_folds
from src.models import build_models
cfg = load_config()
out, reports = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["reports"])
reports.mkdir(parents=True, exist_ok=True)
mols = pd.read_parquet(out / "molecules.parquet")
feats = pd.read_parquet(out / "features.parquet")
assert (mols.mol_id.values == feats.mol_id.values).all(), "molecules and features are not aligned"
X, y = feats.drop(columns="mol_id"), mols.logd.to_numpy()
SEED, N_REPEATS = 0, 5
MIN_ABS_RHO = 0.8 # fixed in advance: every pair inside a group has |Spearman| >= this
def strict_groups(D, min_rho):
    """Complete linkage on 1 - |Spearman|: the largest distance inside a group is <= 1 - min_rho."""
    corr = D.corr(method="spearman").fillna(0).abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 1)
    link = hierarchy.linkage(squareform(1 - corr, checks=False), method="complete")
    return pd.Series(hierarchy.fcluster(link, t=1 - min_rho, criterion="distance"), index=D.columns)
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))
def group_perm(model, Xte, yte, groups, rng):
    """Rise in RMSE when all members of a group are shuffled with the same row order."""
    base = rmse(yte, model.predict(Xte))
    res = {}
    for g, members in groups.items():
        incs = []
        for _ in range(N_REPEATS):
            Xp = Xte.copy()
            Xp[members] = Xte[members].to_numpy()[rng.permutation(len(Xte))]
            incs.append(rmse(yte, model.predict(Xp)) - base)
        res[g] = np.mean(incs)
    return pd.Series(res)
_, prefixes = build_models(cfg["models"], SEED)["HGB_both"]
cols = [c for c in X.columns if c.startswith(prefixes)]
lab = strict_groups(X.filter(regex="^d_"), MIN_ABS_RHO) # unsupervised: uses no logD
groups = {f"g{k}": g.index.tolist() for k, g in lab.groupby(lab) if len(g) > 1}
A = X.filter(regex="^d_").corr(method="spearman").fillna(0).abs()
min_inside = {g: float(A.loc[m, m].to_numpy()[np.triu_indices(len(m), 1)].min()) for g, m in groups.items()}   # OBSERVED, not the threshold
rng = np.random.default_rng(SEED)
single, grouped = [], []
for tr, te in scaffold_folds(mols.scaffold.to_numpy(), cfg["cv"]["n_splits"], SEED):
    model, _ = build_models(cfg["models"], SEED)["HGB_both"]
    model.fit(X[cols].iloc[tr], y[tr]) # one fit per fold, used twice
    r = permutation_importance(model, X[cols].iloc[te], y[te], scoring="neg_root_mean_squared_error",
                               n_repeats=N_REPEATS, random_state=SEED, n_jobs=-1)
    single.append(pd.Series(r.importances_mean, index=cols))
    grouped.append(group_perm(model, X[cols].iloc[te], y[te], groups, rng))
S, G = pd.concat(single, axis=1), pd.concat(grouped, axis=1)
summary = pd.DataFrame({"RMSE_increase": S.mean(1), "fold_SD": S.std(1)}).sort_values("RMSE_increase", ascending=False)
summary.to_csv(reports / "permutation_importance.csv")
print(summary.head(15).round(4))
group_imp = pd.DataFrame({
    "RMSE_increase": G.mean(1), "fold_SD": G.std(1),
    "n_members": [len(groups[g]) for g in G.index],
    "best_single": [summary.loc[groups[g], "RMSE_increase"].max() for g in G.index], # compare with the group
    "min_abs_rho_inside": [min_inside[g] for g in G.index],   # smallest pairwise |Spearman| between members of this group
    "members": [";".join(groups[g]) for g in G.index],
}).sort_values("RMSE_increase", ascending=False)
group_imp.to_csv(reports / "group_importance.csv")
print(group_imp.drop(columns="members").head(15).round(4))