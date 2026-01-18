import pandas as pd
import numpy as np
import re

def safe_best_from_matrix(vals: np.ndarray, colnames):
    finite_mask = np.isfinite(vals)
    row_has_any = finite_mask.any(axis=1)
    vals_safe = np.where(finite_mask, vals, np.inf)
    argmin = vals_safe.argmin(axis=1)

    best_names = np.array([colnames[j] for j in argmin], dtype=object)
    best_values = vals_safe[np.arange(vals.shape[0]), argmin]

    best_names[~row_has_any] = np.nan
    best_values[~row_has_any] = np.nan
    return best_names, best_values

def compute_metrics(df: pd.DataFrame, name_col="Name_base"):
    time_cols = [c for c in df.columns if c.startswith("Time_")]

    # 解析 Time_<strat>_seed_<id>
    parsed = []
    for c in time_cols:
        m = re.match(r"^Time_(.+)_seed_(\d+)$", c)
        if m:
            parsed.append((c, m.group(1), int(m.group(2))))

    strategies = sorted({p[1] for p in parsed})

    out = df[[name_col]].copy()
    for strat in strategies:
        cols = sorted([c for c, s, seed in parsed if s == strat],
                      key=lambda c: int(re.search(r"_seed_(\d+)$", c).group(1)))
        out[f"AvgTime_{strat}"] = df[cols].mean(axis=1, skipna=True)
        out[f"MaxTime_{strat}"] = df[cols].max(axis=1, skipna=True)
        out[f"SeedsUsed_{strat}"] = df[cols].notna().sum(axis=1)

    avg_cols = [c for c in out.columns if c.startswith("AvgTime_")]
    max_cols = [c for c in out.columns if c.startswith("MaxTime_")]

    avg_vals = out[avg_cols].to_numpy(float)
    max_vals = out[max_cols].to_numpy(float)

    best_avg_cols, best_avg_vals = safe_best_from_matrix(avg_vals, avg_cols)
    best_max_cols, best_max_vals = safe_best_from_matrix(max_vals, max_cols)

    out["Best_Avg_Strategy"] = pd.Series(best_avg_cols).str.replace("AvgTime_", "", regex=False)
    out["Best_Avg_Time"] = best_avg_vals

    out["Best_Minimax_Strategy"] = pd.Series(best_max_cols).str.replace("MaxTime_", "", regex=False)
    out["Best_Minimax_Time"] = best_max_vals

    return out

df = pd.read_csv("all_seeds_data.csv")
res = compute_metrics(df)
res.to_csv("strategy_best_by_namebase.csv", index=False)
print(res[["Name_base","Best_Avg_Strategy","Best_Avg_Time","Best_Minimax_Strategy","Best_Minimax_Time"]].head())
