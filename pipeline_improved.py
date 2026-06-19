import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import AgglomerativeClustering
import xgboost as xgb
import shap
import json
from pyDOE2 import lhs

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv("topsis_with_clusters_1.csv")
FEATURES = ["Tm", "rho", "cp", "k", "Lf", "Aavg"]
TARGETS = ["Tmax", "dTmax", "phi_avg"]

X = df[FEATURES].values
Y = df[TARGETS].values

sx = StandardScaler()
sy = StandardScaler()
Xs = sx.fit_transform(X)
Ys = sy.fit_transform(Y)
y_std = sy.scale_
y_mean = sy.mean_

print("Data ready:", X.shape, Y.shape)

# ── 2. Cross-validation ───────────────────────────────────────────────────────
kf = KFold(n_splits=5, shuffle=True, random_state=42)
results = {
    m: {t: {"rmse": [], "mae": [], "r2": []} for t in TARGETS}
    for m in ["BPNN", "XGB", "GPR"]
}

for fold, (tr, te) in enumerate(kf.split(Xs)):
    Xtr, Xte = Xs[tr], Xs[te]
    Ytr, Yte = Ys[tr], Ys[te]

    # BPNN
    for i, t in enumerate(TARGETS):
        m = MLPRegressor(
            hidden_layer_sizes=(64, 64, 32),
            activation="tanh",
            max_iter=2000,
            random_state=42,
            early_stopping=True,
        )
        m.fit(Xtr, Ytr[:, i])
        print(
            f"  [CV Fold {fold+1}] BPNN → {t}: stopped at epoch {m.n_iter_}"
        )  # ← add this

        p = m.predict(Xte)
        results["BPNN"][t]["rmse"].append(
            np.sqrt(mean_squared_error(Yte[:, i], p)) * y_std[i]
        )
        results["BPNN"][t]["mae"].append(mean_absolute_error(Yte[:, i], p) * y_std[i])
        results["BPNN"][t]["r2"].append(r2_score(Yte[:, i], p))

    # XGBoost
    xm = MultiOutputRegressor(
        xgb.XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
    )
    xm.fit(Xtr, Ytr)
    xp = xm.predict(Xte)
    for i, t in enumerate(TARGETS):
        results["XGB"][t]["rmse"].append(
            np.sqrt(mean_squared_error(Yte[:, i], xp[:, i])) * y_std[i]
        )
        results["XGB"][t]["mae"].append(
            mean_absolute_error(Yte[:, i], xp[:, i]) * y_std[i]
        )
        results["XGB"][t]["r2"].append(r2_score(Yte[:, i], xp[:, i]))

    # GPR
    for i, t in enumerate(TARGETS):
        kern = ConstantKernel(1.0) * Matern(
            length_scale=np.ones(Xtr.shape[1]), length_scale_bounds=(1e-3, 1e7), nu=2.5
        ) + WhiteKernel(0.01, noise_level_bounds=(1e-5, 1e2))
        gpr = GaussianProcessRegressor(
            kernel=kern, n_restarts_optimizer=5, normalize_y=True, random_state=42
        )
        gpr.fit(Xtr, Ytr[:, i])
        p = gpr.predict(Xte)
        results["GPR"][t]["rmse"].append(
            np.sqrt(mean_squared_error(Yte[:, i], p)) * y_std[i]
        )
        results["GPR"][t]["mae"].append(mean_absolute_error(Yte[:, i], p) * y_std[i])
        results["GPR"][t]["r2"].append(r2_score(Yte[:, i], p))

    print(f"  Fold {fold+1}/5 done")

# ── 3. Print and save CV results ──────────────────────────────────────────────
print("\n=== CROSS-VALIDATION RESULTS ===")
print(
    f"{'Model':<8} {'Target':<8} {'RMSE':>10} {'±':>6} {'MAE':>10} {'R2':>8} {'±':>6}"
)
print("-" * 60)

final = {}
for mname in ["BPNN", "XGB", "GPR"]:
    final[mname] = {}
    for t in TARGETS:
        r = results[mname][t]
        rmse_m = np.mean(r["rmse"])
        rmse_s = np.std(r["rmse"])
        mae_m = np.mean(r["mae"])
        r2_m = np.mean(r["r2"])
        r2_s = np.std(r["r2"])
        final[mname][t] = {
            "RMSE": rmse_m,
            "RMSE_std": rmse_s,
            "MAE": mae_m,
            "R2": r2_m,
            "R2_std": r2_s,
        }
        print(
            f"{mname:<8} {t:<8} {rmse_m:>10.4f} {rmse_s:>8.4f} "
            f"{mae_m:>10.4f} {r2_m:>8.4f} {r2_s:>6.4f}"
        )

with open("cv_results_improved.json", "w") as f:
    json.dump(final, f, indent=2)
print("\nCV results saved to cv_results_improved.json")

# ── 4. Train final models ─────────────────────────────────────────────────────
print("\nTraining final models on full dataset...")

bpnn_models = []
for i in range(3):
    m = MLPRegressor(
        hidden_layer_sizes=(64, 64, 32),
        activation="tanh",
        max_iter=2000,
        random_state=42,
        early_stopping=True,
    )
    m.fit(Xs, Ys[:, i])
    print(f"  [Final] BPNN → {TARGETS[i]}: stopped at epoch {m.n_iter_}")
    bpnn_models.append(m)

xgb_model = MultiOutputRegressor(
    xgb.XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
)
xgb_model.fit(Xs, Ys)

gpr_models = []
for i in range(3):
    kern = ConstantKernel(1.0) * Matern(
        length_scale=np.ones(Xs.shape[1]), nu=2.5
    ) + WhiteKernel(0.01)
    gpr = GaussianProcessRegressor(
        kernel=kern, n_restarts_optimizer=5, normalize_y=True, random_state=42
    )
    gpr.fit(Xs, Ys[:, i])
    gpr_models.append(gpr)

print("All models trained.")

# ── 5. Generate 900 virtual PCMs via LHS ──────────────────────────────────────
print("\nGenerating 900 virtual PCMs using Latin Hypercube Sampling...")

ranges = {
    "Tm": (X[:, 0].min(), X[:, 0].max()),
    "rho": (X[:, 1].min(), X[:, 1].max()),
    "cp": (X[:, 2].min(), X[:, 2].max()),
    "k": (X[:, 3].min(), X[:, 3].max()),
    "Lf": (X[:, 4].min(), X[:, 4].max()),
}
aavg_vals = df.groupby("C_rate")["Aavg"].mean().values

# LHS: 225 samples in 5D property space
n_prop = 225
lhs_samples = lhs(5, samples=n_prop, criterion="maximin", random_state=42)

# Scale LHS [0,1] to actual property ranges
bounds = np.array(list(ranges.values()))
virtual_props = lhs_samples * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

virtual_rows = []
for aavg in aavg_vals:
    for props in virtual_props:
        virtual_rows.append(np.append(props, aavg))

V = np.array(virtual_rows)
Vs = sx.transform(V)

# GPR predictions + uncertainty
v_preds, v_stds = [], []
for i, gpr in enumerate(gpr_models):
    p, s = gpr.predict(Vs, return_std=True)
    v_preds.append(p)
    v_stds.append(s)

V_pred_scaled = np.column_stack(v_preds)
V_std_scaled = np.column_stack(v_stds)
V_pred = sy.inverse_transform(V_pred_scaled)
V_std = V_std_scaled * y_std

vdf = pd.DataFrame(V, columns=FEATURES)
for i, t in enumerate(TARGETS):
    vdf[t] = V_pred[:, i]
    vdf[f"{t}_std"] = V_std[:, i]

print(f"Virtual PCMs generated: {vdf.shape}")

# ── 6. Entropy-weight TOPSIS ──────────────────────────────────────────────────
print("\nRunning TOPSIS...")

perf_topsis = np.column_stack(
    [
        vdf["Tmax"].values,
        vdf["dTmax"].values,
        np.abs(vdf["phi_avg"].values - 0.5),  # deviation from ideal 0.5
    ]
)

norm = perf_topsis / np.sqrt((perf_topsis**2).sum(axis=0))

n = norm.shape[0]
p_ij = norm / norm.sum(axis=0)
p_ij = np.clip(p_ij, 1e-10, None)
e_j = -(1 / np.log(n)) * (p_ij * np.log(p_ij)).sum(axis=0)
d_j = 1 - e_j
w_j = d_j / d_j.sum()
print(f"  Weights — Tmax:{w_j[0]:.4f}  dTmax:{w_j[1]:.4f}  phi_avg:{w_j[2]:.4f}")

weighted = norm * w_j
ideal_best = weighted.min(axis=0)
ideal_worst = weighted.max(axis=0)
d_plus = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
d_minus = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))
S_score = d_minus / (d_plus + d_minus)

# ── 7. Uncertainty-penalised final score (novel contribution) ─────────────────
uncertainty = V_std.mean(axis=1)

# Normalise uncertainty to [0,1] for fair penalisation
unc_norm = (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min())

LAMBDA = 0.2  # penalty weight — we also save 0.0 and 0.4 for comparison
final_score_00 = S_score
final_score_02 = S_score - 0.2 * unc_norm
final_score_04 = S_score - 0.4 * unc_norm

vdf["TOPSIS_Score"] = S_score
vdf["Uncertainty"] = uncertainty
vdf["Uncertainty_norm"] = unc_norm
vdf["Final_Score_L0.0"] = final_score_00
vdf["Final_Score_L0.2"] = final_score_02
vdf["Final_Score_L0.4"] = final_score_04
vdf["High_Confidence"] = unc_norm < 0.25

print(f"  TOPSIS range:      {S_score.min():.4f} – {S_score.max():.4f}")
print(f"  Final(λ=0.2) range:{final_score_02.min():.4f} – {final_score_02.max():.4f}")

# How many rankings change between λ=0 and λ=0.2?
rank_0 = pd.Series(final_score_00).rank(ascending=False)
rank_02 = pd.Series(final_score_02).rank(ascending=False)
rank_shift = (rank_0 - rank_02).abs()
print(f"  Avg rank shift (λ=0 vs λ=0.2): {rank_shift.mean():.1f} positions")
print(f"  PCMs shifting >50 positions:   {(rank_shift>50).sum()}")

# ── 8. Clustering ─────────────────────────────────────────────────────────────
print("\nClustering...")
cluster_model = AgglomerativeClustering(n_clusters=4, linkage="ward")
vdf["Cluster"] = cluster_model.fit_predict(Vs)
print("  Cluster counts:", vdf["Cluster"].value_counts().to_dict())

# ── 9. Regression per cluster ─────────────────────────────────────────────────
print("\nFitting regression per cluster...")
equations = {}
for c in sorted(vdf["Cluster"].unique()):
    cdf = vdf[vdf["Cluster"] == c]
    Xc = cdf[FEATURES].values
    Yc = cdf["Final_Score_L0.2"].values
    lr = LinearRegression()
    lr.fit(Xc, Yc)
    r2 = r2_score(Yc, lr.predict(Xc))
    equations[int(c)] = {
        "intercept": float(lr.intercept_),
        "coefficients": dict(zip(FEATURES, lr.coef_.tolist())),
        "R2": float(r2),
        "n": int(len(cdf)),
    }
    print(f"  Cluster {c}: n={len(cdf)}, R²={r2:.4f}")
    coef = equations[int(c)]["coefficients"]
    print(
        f"    S = {lr.intercept_:.4f} + "
        + " + ".join([f"{v:.5f}·{k}" for k, v in coef.items()])
    )

with open("equations_improved.json", "w") as f:
    json.dump(equations, f, indent=2)

# ── 10. Save outputs ──────────────────────────────────────────────────────────
vdf.to_csv("virtual_pcms_improved.csv", index=False)

top10 = vdf[vdf["High_Confidence"]].nlargest(10, "Final_Score_L0.2")[
    FEATURES + TARGETS + ["TOPSIS_Score", "Final_Score_L0.2", "Uncertainty", "Cluster"]
]
top10.to_csv("top10_pcms_improved.csv", index=False)

print("\n=== TOP 5 HIGH-CONFIDENCE PCMs (λ=0.2) ===")
print(top10.head().to_string())

print("\n=== FILES SAVED ===")
print("  cv_results_improved.json")
print("  equations_improved.json")
print("  virtual_pcms_improved.csv")
print("  top10_pcms_improved.csv")
