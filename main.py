import pandas as pd
import re

# 1) 读入两个表
best_df = pd.read_csv("strategy_best_by_namebase.csv")   # 里面有 Name_base, Best_Avg_Strategy, Best_Minimax_Strategy
time_df = pd.read_csv("all_seeds_test_data.csv")             # 里面有 Name_base + 各种 Time_<strat>_seed_<id>

# 2) 找出所有 Time 列，并转 long
time_cols = [c for c in time_df.columns if c.startswith("Time_")]

# 只接受形如 Time_<strat>_seed_<id> 的列
pat = re.compile(r"^Time_(.+)_seed_(\d+)$")

tmp = []
for c in time_cols:
    m = pat.match(c)
    if not m:
        continue
    tmp.append((c, m.group(1), int(m.group(2))))

# long 表：Name_base, seed, strat, time
long_df = (
    time_df.melt(id_vars=["Name_base"], value_vars=[x[0] for x in tmp],
                 var_name="col", value_name="time")
    .assign(
        strat=lambda d: d["col"].str.extract(r"^Time_(.+)_seed_\d+$")[0],
        seed=lambda d: d["col"].str.extract(r"_seed_(\d+)$").astype(int),
    )
    .drop(columns=["col"])
)

# 3) 提取 Best_Avg_Strategy 对应的每个 seed time
avg_pick = (
    long_df.merge(best_df[["Name_base", "Best_Avg_Strategy"]], on="Name_base", how="inner")
           .query("strat == Best_Avg_Strategy")
)

avg_wide = (avg_pick.pivot(index="Name_base", columns="seed", values="time")
                    .add_prefix("BestAvgTime_seed_")
                    .reset_index())

# 4) 提取 Best_Minimax_Strategy 对应的每个 seed time
minimax_pick = (
    long_df.merge(best_df[["Name_base", "Best_Minimax_Strategy"]], on="Name_base", how="inner")
           .query("strat == Best_Minimax_Strategy")
)

minimax_wide = (minimax_pick.pivot(index="Name_base", columns="seed", values="time")
                        .add_prefix("BestMinimaxTime_seed_")
                        .reset_index())

# 5) 合并回去（你想要的新表）
out_df = (time_df.merge(best_df[["Name_base","Best_Avg_Strategy","Best_Minimax_Strategy"]],
                        on="Name_base", how="left")
                .merge(avg_wide, on="Name_base", how="left")
                .merge(minimax_wide, on="Name_base", how="left"))


print(out_df.head())
import pandas as pd
import numpy as np

# long_df: 4列 [Name_base, seed, strat, time]
# best_df: 至少有 [Name_base, Best_Avg_Strategy, Best_Minimax_Strategy]

# 1) base 策略：每个实例跨 seed 平均，然后再跨实例平均
base_mean = (long_df.query("strat == 'base'")
                    .groupby("Name_base")["time"].mean()
                    .mean())

# 2) 采用 Best_Avg_Strategy：挑出每个实例对应策略的 time，再同样做两级平均
avg_pick = (long_df.merge(best_df[["Name_base","Best_Avg_Strategy"]], on="Name_base", how="inner")
                  .query("strat == Best_Avg_Strategy"))

best_avg_mean = (avg_pick.groupby("Name_base")["time"].mean()
                        .mean())

# 3) 采用 Best_Minimax_Strategy
minimax_pick = (long_df.merge(best_df[["Name_base","Best_Minimax_Strategy"]], on="Name_base", how="inner")
                      .query("strat == Best_Minimax_Strategy"))

best_minimax_mean = (minimax_pick.groupby("Name_base")["time"].mean()
                            .mean())

# 4) 提升百分比（越大越好）
improve_best_avg = (base_mean - best_avg_mean) / base_mean * 100
improve_best_minimax = (base_mean - best_minimax_mean) / base_mean * 100

print(f"Base 平均时间: {base_mean:.4f}")
print(f"Best_Avg_Strategy 平均时间: {best_avg_mean:.4f} | 提升: {improve_best_avg:.2f}%")
print(f"Best_Minimax_Strategy 平均时间: {best_minimax_mean:.4f} | 提升: {improve_best_minimax:.2f}%")

TIMEOUT = 1800.0

# base：每个 seed 的均值/样本数/超时率
base_seed = (
    long_df.query("strat=='base'")
           .groupby("seed")["time"]
           .agg(base_mean="mean", base_n="count",
                base_timeout_rate=lambda s: (s >= TIMEOUT).mean())
           .reset_index()
)

# Best_Avg：先按 Name_base 选策略，再取该 seed 的 time
bestavg_pick = (
    long_df.merge(best_df[["Name_base","Best_Avg_Strategy"]], on="Name_base", how="inner")
           .query("strat == Best_Avg_Strategy")
)

bestavg_seed = (
    bestavg_pick.groupby("seed")["time"]
                .agg(bestavg_mean="mean", bestavg_n="count",
                     bestavg_timeout_rate=lambda s: (s >= TIMEOUT).mean())
                .reset_index()
)

# Best_Minimax：同理
bestminimax_pick = (
    long_df.merge(best_df[["Name_base","Best_Minimax_Strategy"]], on="Name_base", how="inner")
           .query("strat == Best_Minimax_Strategy")
)

bestminimax_seed = (
    bestminimax_pick.groupby("seed")["time"]
                    .agg(bestminimax_mean="mean", bestminimax_n="count",
                         bestminimax_timeout_rate=lambda s: (s >= TIMEOUT).mean())
                    .reset_index()
)

# 合并 + 提升百分比
seed_summary = (base_seed.merge(bestavg_seed, on="seed", how="outer")
                        .merge(bestminimax_seed, on="seed", how="outer")
               )

seed_summary["bestavg_improve_pct"] = (seed_summary["base_mean"] - seed_summary["bestavg_mean"]) / seed_summary["base_mean"] * 100
seed_summary["bestminimax_improve_pct"] = (seed_summary["base_mean"] - seed_summary["bestminimax_mean"]) / seed_summary["base_mean"] * 100

seed_summary = seed_summary.sort_values("seed").reset_index(drop=True)

print(seed_summary)
# out_df.to_csv("time_with_best_strategy_times.csv", index=False)