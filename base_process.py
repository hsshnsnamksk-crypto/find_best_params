import re
import pandas as pd
import numpy as np
from functools import reduce
i = 7
test_list = [2782479,8238823,1285912835]
all_seeds_data = []
for i in test_list:
    # 1. 读取文件
    with open(f"report-s{i}.txt", "r") as f:
        lines = f.readlines()

    data = []
    for line in lines:
        # 匹配每一行表格数据（跳过表头、分隔线）
        if re.match(r'\s*\d+\s*\|', line):
            # 拆分表格列
            parts = line.strip().split('|')
            if len(parts) < 4:
                continue

            # Time 列（第2列，去掉空格）
            time_str = parts[1].strip().split()[0]  # 取第一个数字
            try:
                time_val = float(time_str)
            except:
                time_val = None

            # PrimalBound, DualBound, Gap%% 列（第3列）
            gap_match = re.search(r'([-\d\.\%]+)\s*$', parts[2].strip())
            if gap_match:
                gap_text = gap_match.group(1).strip().rstrip('%')
                if gap_text in ('', '--', '-', 'NA', 'N/A'):
                    gap_val = None
                else:
                    try:
                        gap_val = float(gap_text)
                    except ValueError:
                        gap_val = None
            else:
                gap_val = None

            # Name 列（第4列）
            name_val = parts[3].strip().split()[0].removeprefix("pre_")

            # MipLogLevel 列：取等号后的第2个分号分隔项，若不存在则退回到第1项或 None
            m = re.search(r'MipLogLevel=(.*)', line, flags=re.IGNORECASE)
            if m:
                fields = [s.strip() for s in m.group(1).split(';')]
                mip_val = fields[1] if len(fields) > 1 and fields[1] else None
            else:
                mip_val = miploglevel=2


            data.append([time_val, gap_val, name_val, mip_val])

    # 2. 转成 DataFrame
    df = pd.DataFrame(data, columns=['Time', 'Gap', 'Name', 'MipLogLevel'])

    # 重命名列为 Params 并替换值：把 'MipLogLevel=2' 或 '2'（不区分大小写）替换为 'base'
    df.rename(columns={'MipLogLevel': 'Params'}, inplace=True)
    def normalize_params(x):
        if x is None:
            return None
        s = str(x).strip()
        if s == '':
            return None
        low = s.lower()
        if low in ('miploglevel=2', '2'):
            return 'base'
        return s

    df['Params'] = df['Params'].apply(normalize_params)

    # 3. 按 Params 分割并拼接（最多取前 5 个不同的 Params）
    parts = []
    unique_params = list(df['Params'].fillna('None').astype(str).unique())
    selected_params = unique_params
    for p in selected_params:
        sub = df[df['Params'].fillna('None').astype(str) == p].copy().reset_index(drop=True)
        # 为每个子表重命名列：原列名 + '_' + Params 内容（排除 Params 列本身）
        rename_map = {c: f"{c}_{p}" for c in sub.columns if c != 'Params'}
        sub.rename(columns=rename_map, inplace=True)
        if 'Params' in sub.columns:
            sub.drop(columns=['Params'], inplace=True)
        parts.append(sub)

    # 横向拼接（index 对齐，长度不同时填 NaN）
    if parts:
        result = pd.concat(parts, axis=1)
    else:
        result = pd.DataFrame()
    # 4. 计算每行的 Virtual_Best_Param：在以 'Time_' 开头的列中取最小值对应的 Params 后缀
    time_cols = [c for c in result.columns if c.startswith('Time_')]
    if len(time_cols) > 0:
        def _best_param_for_row(row):
            vals = row[time_cols]
            non_na = vals.dropna()
            if non_na.empty:
                return None
            min_col = non_na.idxmin()
            return min_col.split('_', 1)[1] if '_' in min_col else None

        result['Virtual_Best_Param'] = result.apply(_best_param_for_row, axis=1)
    else:
        result['Virtual_Best_Param'] = None
    

    # 5. 保存为 CSV
    # df.to_csv("extracted.csv", index=False)
    # 计算 Geometric Mean 辅助函数
    def geometric_mean(values, shift=0.0):
        arr = np.array(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return np.nan
        if shift and shift != 0.0:
            # 计算 shifted geomean: exp(mean(log(x + shift)))
            shifted = arr + shift
            if np.any(shifted <= 0):
                return np.nan
            return float(np.exp(np.mean(np.log(shifted))))
        else:
            # 常规 geomean: 仅对正值定义
            pos = arr[arr > 0]
            if pos.size == 0:
                return np.nan
            return float(np.exp(np.mean(np.log(pos))))

    # 计算每行的 Geomean 与 Shifted Geomean（shift=10），基于前 5 个以 'Time_' 开头的列
    time_cols = [c for c in result.columns if c.startswith('Time_')][:5]
    if time_cols:
        result['Geomean'] = result[time_cols].apply(lambda r: geometric_mean(r.values, shift=0.0), axis=1)
        result['Shifted_Geomean_shift10'] = result[time_cols].apply(lambda r: geometric_mean(r.values, shift=10.0), axis=1)
       
    
    # 保存主结果（包含每行的 Geomean 与 Shifted_Geomean_shift10）
    result.to_csv(f"seed{i}_data.csv", index=False)
    suffix = f"_seed_{i}"
    df2 = result.rename(columns={c:  c + suffix for c  in result.columns if c != 'Name_base'})
    all_seeds_data.append(df2)
# --- 循环结束，开始合并 ---

if all_seeds_data:
    print("开始合并所有表格...")
    
    # 使用 reduce 和 merge 进行外连接 (outer join)
    # 这样即使某些 seed 缺少某些 Name 的数据，也不会丢失行，缺失处填 NaN
    final_df = reduce(lambda left, right: pd.merge(left, right, on='Name_base', how='outer'), all_seeds_data)
    final_df.to_csv("all_seeds_test_data.csv", index=False)    
    print("合并完成，保存为 all_seeds_test_data.csv")
    

