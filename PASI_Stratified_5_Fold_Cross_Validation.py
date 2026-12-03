import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

df = pd.read_csv("Intro_Litreview_60.csv")
df = df[df["Group (Factor)"].isin(["High_Status", "Low_Status"])].reset_index(drop=True)

def compute_pasi(row, params):
    mdd = float(row["MDD (tokens)"])
    msyn = float(row["MR (%)"]) / 100.0
    mimp = float(row["Mimp (%)"]) / 100.0
    mmat = float(row["Mmat (%)"]) / 100.0
    msem = float(row["Msem (%)"]) / 100.0
    mprod = float(row["Mprod (%)"]) / 100.0
    mstyl = float(row["Mstyl (%)"]) / 100.0
    mstat = float(row["Mstat (%)"]) / 100.0

    syn_bal = np.exp(-(
        ((mdd - params["mu_mdd"]) ** 2) / (2 * 0.35 ** 2) +
        ((msyn - params["mu_syn"]) ** 2) / (2 * 0.038 ** 2) +
        ((mimp - params["mu_imp"]) ** 2) / (2 * 0.050 ** 2)
    ))

    s_prod = 1.0 / (1.0 + np.exp(-22.0 * (mprod - params["t_prod"])))
    s_mat = 1.0 / (1.0 + np.exp(-25.0 * (mmat - params["t_mat"])))
    s_sem = np.exp(-((msem - params["mu_sem"]) ** 2) / (2 * 0.050 ** 2))

    max_styl = params["t_styl"] + 0.08
    if mstyl < params["t_styl"]:
        s_styl = 1.0 / (1.0 + np.exp(-30.0 * (mstyl - params["t_styl"])))
    elif mstyl > max_styl:
        s_styl = np.exp(-((mstyl - max_styl) ** 2) / (2 * 0.04 ** 2))
    else:
        s_styl = 1.0

    max_stat = params["t_stat"] + 0.07
    if mstat < params["t_stat"]:
        s_stat = 1.0 / (1.0 + np.exp(-25.0 * (mstat - params["t_stat"])))
    elif mstat > max_stat:
        s_stat = np.exp(-((mstat - max_stat) ** 2) / (2 * 0.035 ** 2))
    else:
        s_stat = 1.0

    mark_den = 0.35 * s_prod + 0.25 * s_styl + 0.15 * s_mat + 0.15 * s_sem + 0.10 * s_stat
    return np.clip(100.0 * (0.40 * syn_bal + 0.60 * mark_den), 5.0, 100.0)

# 1. Базовые некалиброванные параметры (Full Text Humanities)
base_params = {
    "mu_mdd": 2.42, "mu_syn": 0.088, "mu_imp": 0.485, "mu_sem": 0.295,
    "t_prod": 0.565, "t_styl": 0.135, "t_mat": 0.105, "t_stat": 0.090
}
df["PASI_uncalibrated"] = df.apply(compute_pasi, params=base_params, axis=1)

# 2. 5-fold стратифицированная кросс-валидация (без sklearn)
rng = np.random.default_rng(42)
cited_idx = rng.permutation(df[df["Group (Factor)"] == "High_Status"].index.to_numpy())
uncited_idx = rng.permutation(df[df["Group (Factor)"] == "Low_Status"].index.to_numpy())

oof_pasi = np.zeros(len(df))
for fold in range(5):
    test_idx = np.concatenate([cited_idx[fold::5], uncited_idx[fold::5]])
    train_df = df.drop(index=test_idx)
    train_cited = train_df[train_df["Group (Factor)"] == "High_Status"]
    
    fold_params = {
        "mu_mdd": train_cited["MDD (tokens)"].astype(float).mean(),
        "mu_syn": train_cited["MR (%)"].astype(float).mean() / 100.0,
        "mu_imp": train_cited["Mimp (%)"].astype(float).mean() / 100.0,
        "mu_sem": train_cited["Msem (%)"].astype(float).mean() / 100.0,
        "t_prod": train_cited["Mprod (%)"].astype(float).mean() / 100.0 - 0.015,
        "t_styl": train_cited["Mstyl (%)"].astype(float).mean() / 100.0 - 0.005,
        "t_mat": train_cited["Mmat (%)"].astype(float).mean() / 100.0 - 0.002,
        "t_stat": train_cited["Mstat (%)"].astype(float).mean() / 100.0 - 0.001,
    }
    oof_pasi[test_idx] = df.loc[test_idx].apply(compute_pasi, params=fold_params, axis=1)

df["PASI_5fold_OOF"] = oof_pasi

for col in ["PASI_uncalibrated", "PASI_5fold_OOF"]:
    c = df[df["Group (Factor)"] == "High_Status"][col]
    u = df[df["Group (Factor)"] == "Low_Status"][col]
    stat, p = mannwhitneyu(c, u, alternative="two-sided")
    r = (2 * stat) / (len(c) * len(u)) - 1
    print(f"{col}: Cited Mdn={c.median():.2f} (IQR={c.quantile(0.75)-c.quantile(0.25):.2f}) vs "
          f"Uncited Mdn={u.median():.2f} (IQR={u.quantile(0.75)-u.quantile(0.25):.2f}) | U={stat}, p={p:.4f}, r={r:.2f}")
