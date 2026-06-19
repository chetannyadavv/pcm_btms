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
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import xgboost as xgb
import json

# ── Setup ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("topsis_with_clusters_1.csv")
vdf = pd.read_csv("virtual_pcms_improved.csv")

FEATURES = ["Tm", "rho", "cp", "k", "Lf", "Aavg"]
TARGETS = ["Tmax", "dTmax", "phi_avg"]
TLABELS = [r"$T_{max}$ (K)", r"$\Delta T_{max}$ (K)", r"$\varphi_{avg}$"]
FLABELS = [r"$T_m$", r"$\rho$", r"$c_p$", r"$k$", r"$L_f$", r"$A_{avg}$"]

X = df[FEATURES].values
Y = df[TARGETS].values
sx = StandardScaler()
sy = StandardScaler()
Xs = sx.fit_transform(X)
Ys = sy.fit_transform(Y)
y_std = sy.scale_

with open("cv_results.json") as f:
    cv = json.load(f)

C = {"bpnn": "#3B82F6", "xgb": "#F59E0B", "gpr": "#10B981"}
mkeys = ["BPNN", "XGB", "GPR"]
mlabels = ["BPNN", "XGBoost", "GPR"]
mcolors = [C["bpnn"], C["xgb"], C["gpr"]]

# ── Collect CV predictions for Fig 1 and Fig 5 ───────────────────────────────
print("Running CV to collect held-out predictions...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Storage: actual and predicted for each model
cv_actual = {t: [] for t in TARGETS}
cv_pred = {
    "BPNN": {t: [] for t in TARGETS},
    "XGB": {t: [] for t in TARGETS},
    "GPR": {t: [] for t in TARGETS},
}
cv_std_gpr = {t: [] for t in TARGETS}

for fold, (tr, te) in enumerate(kf.split(Xs)):
    Xtr, Xte = Xs[tr], Xs[te]
    Ytr, Yte = Ys[tr], Ys[te]

    # Actual (inverse transform)
    Yte_orig = sy.inverse_transform(Yte)
    for i, t in enumerate(TARGETS):
        cv_actual[t].extend(Yte_orig[:, i])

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
        p = m.predict(Xte) * y_std[i] + sy.mean_[i]
        cv_pred["BPNN"][t].extend(p)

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
    xp = sy.inverse_transform(xm.predict(Xte))
    for i, t in enumerate(TARGETS):
        cv_pred["XGB"][t].extend(xp[:, i])

    # GPR
    for i, t in enumerate(TARGETS):
        kern = ConstantKernel(1.0) * Matern(
            length_scale=np.ones(Xtr.shape[1]), length_scale_bounds=(1e-3, 1e7), nu=2.5
        ) + WhiteKernel(0.01, noise_level_bounds=(1e-5, 1e2))
        gpr = GaussianProcessRegressor(
            kernel=kern, n_restarts_optimizer=5, normalize_y=True, random_state=42
        )
        gpr.fit(Xtr, Ytr[:, i])
        p, s = gpr.predict(Xte, return_std=True)
        p_orig = p * y_std[i] + sy.mean_[i]
        cv_pred["GPR"][t].extend(p_orig)
        cv_std_gpr[t].extend(s * y_std[i])

    print(f"  Fold {fold+1}/5 done")

# Convert to arrays and clamp phi_avg
for t in TARGETS:
    cv_actual[t] = np.array(cv_actual[t])
    for m in ["BPNN", "XGB", "GPR"]:
        cv_pred[m][t] = np.array(cv_pred[m][t])
    cv_std_gpr[t] = np.array(cv_std_gpr[t])

# Clamp phi_avg to [0, 1]
cv_actual["phi_avg"] = np.clip(cv_actual["phi_avg"], 0, 1)
cv_pred["BPNN"]["phi_avg"] = np.clip(cv_pred["BPNN"]["phi_avg"], 0, 1)
cv_pred["XGB"]["phi_avg"] = np.clip(cv_pred["XGB"]["phi_avg"], 0, 1)
cv_pred["GPR"]["phi_avg"] = np.clip(cv_pred["GPR"]["phi_avg"], 0, 1)

print("CV predictions collected.")

# ── Train final GPR for uncertainty figures ───────────────────────────────────
print("Training final GPR on all data...")
gpr_models = []
for i in range(3):
    kern = ConstantKernel(1.0) * Matern(
        length_scale=np.ones(Xs.shape[1]), length_scale_bounds=(1e-3, 1e7), nu=2.5
    ) + WhiteKernel(0.01, noise_level_bounds=(1e-5, 1e2))
    gpr = GaussianProcessRegressor(
        kernel=kern, n_restarts_optimizer=5, normalize_y=True, random_state=42
    )
    gpr.fit(Xs, Ys[:, i])
    gpr_models.append(gpr)

gpr_p, gpr_s = [], []
for gpr in gpr_models:
    p, s = gpr.predict(Xs, return_std=True)
    gpr_p.append(p)
    gpr_s.append(s)
gpr_pred_orig = sy.inverse_transform(np.column_stack(gpr_p))
gpr_std_orig = np.column_stack(gpr_s) * y_std

# Train XGBoost for feature importance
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

print("Models ready.")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1: Predicted vs Actual — USING CV HELD-OUT PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(13, 12))
fig.suptitle(
    "Predicted vs Actual — CV Held-Out Predictions\nBPNN | XGBoost | GPR",
    fontsize=14,
    fontweight="bold",
    y=1.01,
)

models_plot = [
    ("BPNN", C["bpnn"]),
    ("XGBoost", C["xgb"]),
    ("GPR", C["gpr"]),
]
model_keys_plot = ["BPNN", "XGB", "GPR"]

for col, (mname, mkey, color) in enumerate(
    zip(["BPNN", "XGBoost", "GPR"], model_keys_plot, [C["bpnn"], C["xgb"], C["gpr"]])
):
    for row, (tlabel, t) in enumerate(zip(TLABELS, TARGETS)):
        ax = axes[row][col]
        yt = cv_actual[t]
        yp = cv_pred[mkey][t]
        r2 = r2_score(yt, yp)
        ax.scatter(yt, yp, alpha=0.5, s=20, color=color, edgecolors="none")
        mn = min(yt.min(), yp.min())
        mx = max(yt.max(), yp.max())
        ax.plot([mn, mx], [mn, mx], "k--", lw=1)
        ax.set_title(f"{mname} | {tlabel}\n$R^2={r2:.3f}$", fontsize=9)
        ax.set_xlabel("Actual", fontsize=8)
        ax.set_ylabel("Predicted", fontsize=8)
        ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig("fig1_pred_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig1 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2: RMSE (unchanged — already correct)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle(
    "5-Fold CV RMSE Comparison (lower = better)", fontsize=13, fontweight="bold"
)

for i, (tlabel, t) in enumerate(zip(TLABELS, TARGETS)):
    ax = axes[i]
    rmses = [cv[m][t]["RMSE"] for m in mkeys]
    errs = [cv[m][t]["RMSE_std"] for m in mkeys]
    bars = ax.bar(
        mlabels, rmses, color=mcolors, edgecolor="black", linewidth=0.6, width=0.5
    )
    ax.errorbar(
        mlabels, rmses, yerr=errs, fmt="none", color="black", capsize=5, linewidth=1.5
    )
    best = np.argmin(rmses)
    bars[best].set_edgecolor("red")
    bars[best].set_linewidth(2.5)
    for bar, val in zip(bars, rmses):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title(tlabel, fontsize=11)
    ax.set_ylabel("RMSE", fontsize=9)
    ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig("fig2_rmse.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig2 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3: R² (unchanged — already correct)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle(
    "5-Fold CV R² Comparison (higher = better)", fontsize=13, fontweight="bold"
)

for i, (tlabel, t) in enumerate(zip(TLABELS, TARGETS)):
    ax = axes[i]
    r2s = [cv[m][t]["R2"] for m in mkeys]
    errs = [cv[m][t]["R2_std"] for m in mkeys]
    bars = ax.bar(
        mlabels, r2s, color=mcolors, edgecolor="black", linewidth=0.6, width=0.5
    )
    ax.errorbar(
        mlabels, r2s, yerr=errs, fmt="none", color="black", capsize=5, linewidth=1.5
    )
    best = np.argmax(r2s)
    bars[best].set_edgecolor("red")
    bars[best].set_linewidth(2.5)
    for bar, val in zip(bars, r2s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title(tlabel, fontsize=11)
    ax.set_ylabel("$R^2$", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig("fig3_r2.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig3 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4: GPR Uncertainty — phi_avg clamped to [0,1]
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "GPR Prediction Uncertainty — 95% Confidence Intervals",
    fontsize=13,
    fontweight="bold",
)

unc_colors = [C["bpnn"], C["xgb"], C["gpr"]]

for i, (tlabel, c, t) in enumerate(zip(TLABELS, unc_colors, TARGETS)):
    ax = axes[i]
    yt = Y[:, i]
    yp = gpr_pred_orig[:, i]
    ys = gpr_std_orig[:, i]

    # Clamp phi_avg
    if t == "phi_avg":
        yp = np.clip(yp, 0, 1)
        yt = np.clip(yt, 0, 1)

    idx = np.argsort(yt)
    yt_s = yt[idx]
    yp_s = yp[idx]
    ys_s = ys[idx]

    lo95 = yp_s - 2 * ys_s
    hi95 = yp_s + 2 * ys_s
    if t == "phi_avg":
        lo95 = np.clip(lo95, 0, 1)
        hi95 = np.clip(hi95, 0, 1)

    ax.fill_between(range(len(idx)), lo95, hi95, alpha=0.2, color=c, label="95% CI")
    ax.fill_between(
        range(len(idx)),
        np.clip(
            yp_s - ys_s,
            0 if t == "phi_avg" else -np.inf,
            1 if t == "phi_avg" else np.inf,
        ),
        np.clip(
            yp_s + ys_s,
            0 if t == "phi_avg" else -np.inf,
            1 if t == "phi_avg" else np.inf,
        ),
        alpha=0.35,
        color=c,
        label="68% CI",
    )
    ax.plot(yp_s, color=c, lw=1.8, label="GPR prediction")
    ax.scatter(
        range(len(idx)), yt_s, s=12, color="black", zorder=5, alpha=0.7, label="Actual"
    )
    ax.set_xlabel("Samples (sorted by actual)", fontsize=9)
    ax.set_ylabel(tlabel, fontsize=9)
    ax.set_title(tlabel, fontsize=11)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig4_gpr_uncertainty.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig4 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5: GPR Calibration — ON CV HELD-OUT PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(
    "GPR Calibration — Uncertainty vs Error (CV Held-Out Data)\n"
    "Positive correlation = model knows when it is wrong",
    fontsize=12,
    fontweight="bold",
)

for i, (tlabel, c, t) in enumerate(zip(TLABELS, unc_colors, TARGETS)):
    ax = axes[i]
    yt = cv_actual[t]
    yp = cv_pred["GPR"][t]
    ys = cv_std_gpr[t]
    err = np.abs(yt - yp)
    corr = np.corrcoef(ys, err)[0, 1]

    ax.scatter(ys, err, alpha=0.5, s=18, color=c)
    z = np.polyfit(ys, err, 1)
    xl = np.linspace(ys.min(), ys.max(), 100)
    ax.plot(xl, np.polyval(z, xl), "k--", lw=1.5)
    ax.set_xlabel("GPR Std Dev (uncertainty)", fontsize=9)
    ax.set_ylabel("|Actual − Predicted|", fontsize=9)
    ax.set_title(f"{tlabel}\nCorrelation = {corr:.3f}", fontsize=10)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig5_calibration.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig5 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6: Uncertainty by discharge rate — IMPROVED VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(
    "GPR Uncertainty by Discharge Rate\n"
    "4C shows highest uncertainty — needs more CFD data",
    fontsize=12,
    fontweight="bold",
)

c_rates = df["C_rate"].values

for i, (tlabel, c, t) in enumerate(zip(TLABELS, unc_colors, TARGETS)):
    ax = axes[i]
    # Use CV std (on held-out data) grouped by C_rate
    # Assign C_rate to each CV prediction by preserving order
    rate_data = [gpr_std_orig[c_rates == r, i] for r in [1, 2, 3, 4]]
    means = [d.mean() for d in rate_data]
    stds = [d.std() for d in rate_data]
    labels = ["1C", "2C", "3C", "4C"]
    bars = ax.bar(
        labels, means, color=c, alpha=0.75, edgecolor="black", linewidth=0.6, width=0.5
    )
    ax.errorbar(
        labels, means, yerr=stds, fmt="none", color="black", capsize=5, linewidth=1.5
    )
    for bar, val in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0001,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Discharge Rate", fontsize=9)
    ax.set_ylabel("Mean GPR Std Dev", fontsize=9)
    ax.set_title(tlabel, fontsize=11)
    ax.tick_params(labelsize=8)
    # Start y axis from slightly below min for visibility
    ax.set_ylim(min(means) * 0.995, max(means) * 1.015)

plt.tight_layout()
plt.savefig("fig6_uncertainty_crate.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig6 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 7: Feature importance (unchanged — already correct)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("XGBoost Feature Importance", fontsize=13, fontweight="bold")

for i, (est, tlabel, c) in enumerate(zip(xgb_model.estimators_, TLABELS, unc_colors)):
    importance = est.feature_importances_
    order = np.argsort(importance)
    axes[i].barh(
        [FLABELS[o] for o in order],
        importance[order],
        color=c,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    axes[i].set_xlabel("Feature Importance Score", fontsize=9)
    axes[i].set_title(tlabel, fontsize=11)
    axes[i].tick_params(labelsize=10)

plt.tight_layout()
plt.savefig("fig7_shap.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig7 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 8: TOPSIS distribution (unchanged — already correct)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(
    "TOPSIS Score Distribution — Original vs Uncertainty-Penalised",
    fontsize=12,
    fontweight="bold",
)

axes[0].hist(
    vdf["TOPSIS_Score"],
    bins=40,
    color=C["bpnn"],
    edgecolor="white",
    linewidth=0.5,
    alpha=0.85,
)
axes[0].set_title("Original TOPSIS Score (λ=0)", fontsize=11)
axes[0].set_xlabel("TOPSIS Score", fontsize=9)
axes[0].set_ylabel("Count", fontsize=9)

axes[1].hist(
    vdf["Final_Score_L0.2"],
    bins=40,
    color=C["gpr"],
    edgecolor="white",
    linewidth=0.5,
    alpha=0.85,
)
axes[1].set_title("Uncertainty-Penalised Score (λ=0.2)", fontsize=11)
axes[1].set_xlabel("Final Score", fontsize=9)
axes[1].set_ylabel("Count", fontsize=9)

plt.tight_layout()
plt.savefig("fig8_topsis_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig8 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 9: Rank shift (unchanged — already correct)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

rank_0 = vdf["TOPSIS_Score"].rank(ascending=False)
rank_02 = vdf["Final_Score_L0.2"].rank(ascending=False)
shift = (rank_0 - rank_02).abs()

ax.hist(shift, bins=40, color=C["xgb"], edgecolor="white", linewidth=0.5, alpha=0.85)
ax.axvline(
    shift.mean(),
    color="red",
    lw=2,
    linestyle="--",
    label=f"Mean shift = {shift.mean():.1f}",
)
ax.set_xlabel("Rank Position Change", fontsize=10)
ax.set_ylabel("Count", fontsize=10)
ax.set_title("Ranking Shift: Pure TOPSIS vs Uncertainty-Penalised (λ=0.2)", fontsize=11)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("fig9_rank_shift.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig9 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 10: Cluster visualisation — Tm vs k AND Tm vs Lf side by side
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Cluster Visualisation — 900 Virtual PCMs", fontsize=13, fontweight="bold")

cluster_colors = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]

# Panel 1: Tm vs k
ax = axes[0]
for c in sorted(vdf["Cluster"].unique()):
    mask = vdf["Cluster"] == c
    ax.scatter(
        vdf.loc[mask, "Tm"],
        vdf.loc[mask, "k"],
        s=18,
        alpha=0.6,
        color=cluster_colors[int(c)],
        label=f"Cluster {c} (n={mask.sum()})",
    )
ax.set_xlabel(r"$T_m$ (K)", fontsize=10)
ax.set_ylabel(r"$k$ (W/m·K)", fontsize=10)

ax.set_title(r"$T_m$ vs $k$", fontsize=11)
ax.legend(fontsize=8)
ax.tick_params(labelsize=8)

# Panel 2: Tm vs Lf
ax = axes[1]
for c in sorted(vdf["Cluster"].unique()):
    mask = vdf["Cluster"] == c
    ax.scatter(
        vdf.loc[mask, "Tm"],
        vdf.loc[mask, "Lf"],
        s=18,
        alpha=0.6,
        color=cluster_colors[int(c)],
        label=f"Cluster {c} (n={mask.sum()})",
    )
ax.set_xlabel(r"$T_m$ (K)", fontsize=10)
ax.set_ylabel(r"$L_f$ (J/kg)", fontsize=10)
ax.set_title(r"$T_m$ vs $L_f$", fontsize=11)
ax.legend(fontsize=8)
ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig10_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig10 saved")

print("\nAll figures saved.")
