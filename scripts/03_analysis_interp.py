"""Which columns does HGB_both rely on? Permutation importance on held-out scaffold folds (mean and
SD over folds), then again after collapsing near-copy descriptors. Saves CSVs; no LLM here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.inspection import permutation_importance
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from src.config import load_config
from src.scaffold import scaffold_folds
from src.models import build_models

cfg = load_config()
out, reports = cfg["paths"]["processed"], cfg["paths"]["reports"]
mols = pd.read_parquet(out / "molecules.parquet")
feats = pd.read_parquet(out / "features.parquet")
X, y = feats.drop(columns="mol_id"), mols.logd.to_numpy()
SEED, N_REPEATS = 0, 5


def perm_importance(cols):
    """Train HGB_both on `cols` per scaffold fold; shuffle each column on TEST molecules. Mean and SD over folds."""
    imps = []
    for tr, te in scaffold_folds(mols.scaffold.to_numpy(), cfg["cv"]["n_splits"], SEED):
        model, _ = build_models(cfg["models"], SEED)["HGB_both"]
        model.fit(X[cols].iloc[tr], y[tr])
        r = permutation_importance(model, X[cols].iloc[te], y[te], scoring="neg_root_mean_squared_error",
                                   n_repeats=N_REPEATS, random_state=SEED, n_jobs=-1)
        imps.append(pd.Series(r.importances_mean, index=cols))
    M = pd.concat(imps, axis=1)
    return pd.DataFrame({"RMSE_increase": M.mean(1), "fold_SD": M.std(1)}).sort_values("RMSE_increase", ascending=False)


# run 1: all columns
_, prefixes = build_models(cfg["models"], SEED)["HGB_both"]
cols = [c for c in X.columns if c.startswith(prefixes)]
summary = perm_importance(cols)
print(summary.head(15).round(4))
summary.to_csv(reports / "permutation_importance.csv")

# run 2: near-copy descriptors collapsed (Ward clusters cut at 0.5 on 1 - |Spearman|), one representative each
D = X.filter(regex="^d_")
corr = D.corr(method="spearman").fillna(0).to_numpy()
link = hierarchy.ward(squareform(1 - abs(corr), checks=False))
cluster = pd.Series(hierarchy.fcluster(link, t=0.5, criterion="distance"), index=D.columns)
rep_of = cluster.groupby(cluster).transform(lambda s: summary.loc[s.index, "RMSE_increase"].idxmax())
fp = [c for c in cols if c.startswith("fp_")]
summary_grouped = perm_importance(rep_of.unique().tolist() + fp)
print(summary_grouped.head(15).round(4))
summary_grouped.to_csv(reports / "permutation_importance_grouped.csv")
pd.DataFrame({"cluster": cluster, "representative": rep_of}).to_csv(reports / "descriptor_clusters.csv")