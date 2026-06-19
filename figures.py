import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
import xgboost as xgb
import shap
import json
import warnings

warnings.filterwarnings("ignore")

# ── Setup ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("topsis_with_clusters_1.csv")
vdf = pd.read_csv("virtual_pcms_improved.csv")
vdf_imp = pd.read_csv("virtual_pcms_improved.csv")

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

with open("cv_results_improved.json") as f:
    cv = json.load(f)

# ── Train final models ────────────────────────────────────────────────────────
print("Training models for figures...")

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
        length_scale=np.ones(Xs.shape[1]), length_scale_bounds=(1e-3, 1e7), nu=2.5
    ) + WhiteKernel(0.01, noise_level_bounds=(1e-5, 1e2))
    gpr = GaussianProcessRegressor(
        kernel=kern, n_restarts_optimizer=5, normalize_y=True, random_state=42
    )
    gpr.fit(Xs, Ys[:, i])
    gpr_models.append(gpr)

# Predictions in original units
bpnn_pred = sy.inverse_transform(np.column_stack([m.predict(Xs) for m in bpnn_models]))
xgb_pred = sy.inverse_transform(xgb_model.predict(Xs))

gpr_p, gpr_s = [], []
for gpr in gpr_models:
    p, s = gpr.predict(Xs, return_std=True)
    gpr_p.append(p)
    gpr_s.append(s)
gpr_pred = sy.inverse_transform(np.column_stack(gpr_p))
gpr_std = np.column_stack(gpr_s) * y_std

print("Models ready.")

C = {
    "bpnn": "#3B82F6",
    "xgb": "#F59E0B",
    "gpr": "#10B981",
    "navy": "#1F3864",
    "gray": "#6B7280",
    "light": "#F3F4F6",
}

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1: Predicted vs Actual
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(13, 12))
fig.suptitle(
    "Predicted vs Actual — BPNN | XGBoost | GPR", fontsize=14, fontweight="bold", y=1.01
)

models_data = [
    ("BPNN", bpnn_pred, C["bpnn"]),
    ("XGBoost", xgb_pred, C["xgb"]),
    ("GPR", gpr_pred, C["gpr"]),
]

for col, (mname, pred, color) in enumerate(models_data):
    for row, (tlabel, ti) in enumerate(zip(TLABELS, range(3))):
        ax = axes[row][col]
        yt = Y[:, ti]
        yp = pred[:, ti]
        r2 = r2_score(yt, yp)
        ax.scatter(yt, yp, alpha=0.6, s=25, color=color, edgecolors="none")
        mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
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
# FIG 2: RMSE Comparison
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle(
    "5-Fold CV RMSE Comparison (lower = better)", fontsize=13, fontweight="bold"
)

mkeys = ["BPNN", "XGB", "GPR"]
mlabels = ["BPNN", "XGBoost", "GPR"]
mcolors = [C["bpnn"], C["xgb"], C["gpr"]]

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
# FIG 3: R² Comparison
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
# FIG 4: GPR Uncertainty Bands
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "GPR Prediction Uncertainty — 95% Confidence Intervals",
    fontsize=13,
    fontweight="bold",
)

unc_colors = [C["bpnn"], C["xgb"], C["gpr"]]

for i, (tlabel, c) in enumerate(zip(TLABELS, unc_colors)):
    ax = axes[i]
    idx = np.argsort(Y[:, i])
    yt = Y[idx, i]
    yp = gpr_pred[idx, i]
    ys = gpr_std[idx, i]

    ax.fill_between(
        range(len(idx)), yp - 2 * ys, yp + 2 * ys, alpha=0.2, color=c, label="95% CI"
    )
    ax.fill_between(
        range(len(idx)), yp - ys, yp + ys, alpha=0.35, color=c, label="68% CI"
    )
    ax.plot(yp, color=c, lw=1.8, label="GPR prediction")
    ax.scatter(
        range(len(idx)), yt, s=12, color="black", zorder=5, alpha=0.7, label="Actual"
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
# FIG 5: GPR Calibration
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(
    "GPR Calibration — Does Uncertainty Predict Error?", fontsize=13, fontweight="bold"
)

for i, (tlabel, c) in enumerate(zip(TLABELS, unc_colors)):
    ax = axes[i]
    err = np.abs(Y[:, i] - gpr_pred[:, i])
    std = gpr_std[:, i]
    corr = np.corrcoef(std, err)[0, 1]
    ax.scatter(std, err, alpha=0.5, s=18, color=c)
    z = np.polyfit(std, err, 1)
    xl = np.linspace(std.min(), std.max(), 100)
    ax.plot(xl, np.polyval(z, xl), "k--", lw=1.5)
    ax.set_xlabel("GPR Std Dev", fontsize=9)
    ax.set_ylabel("|Actual − Predicted|", fontsize=9)
    ax.set_title(f"{tlabel}\nCorrelation = {corr:.3f}", fontsize=10)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig5_calibration.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig5 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6: Uncertainty by discharge rate
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("GPR Uncertainty by Discharge Rate", fontsize=13, fontweight="bold")

c_rates = df["C_rate"].values

for i, (tlabel, c) in enumerate(zip(TLABELS, unc_colors)):
    ax = axes[i]
    data = [gpr_std[c_rates == r, i] for r in [1, 2, 3, 4]]
    bp = ax.boxplot(
        data,
        labels=["1C", "2C", "3C", "4C"],
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xlabel("Discharge Rate", fontsize=9)
    ax.set_ylabel("GPR Std Dev", fontsize=9)
    ax.set_title(tlabel, fontsize=11)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig6_uncertainty_crate.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig6 saved")

# ── FIG 7: Feature Importance (XGBoost built-in) ─────────────────────────────
print("Computing feature importance...")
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
# FIG 8: TOPSIS score distribution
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
    vdf_imp["Final_Score_L0.2"],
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
# FIG 9: Ranking shift — λ=0 vs λ=0.2
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

rank_0 = vdf_imp["TOPSIS_Score"].rank(ascending=False)
rank_02 = vdf_imp["Final_Score_L0.2"].rank(ascending=False)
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
ax.set_title(
    "Ranking Shift: Pure TOPSIS vs Uncertainty-Penalised (λ=0.2)\n"
    "Shows how many PCMs move rank when uncertainty is penalised",
    fontsize=11,
)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("fig9_rank_shift.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig9 saved")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 10: Cluster visualisation
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Cluster Visualisation — Virtual PCMs", fontsize=13, fontweight="bold")

cluster_colors = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]

for ax, (vd, title) in zip(
    axes,
    [
        (vdf, "Original Pipeline (Uniform Sampling)"),
        (vdf_imp, "Improved Pipeline (LHS + λ=0.2)"),
    ],
):
    for c in sorted(vd["Cluster"].unique()):
        mask = vd["Cluster"] == c
        ax.scatter(
            vd.loc[mask, "Tm"],
            vd.loc[mask, "k"],
            s=15,
            alpha=0.5,
            color=cluster_colors[c],
            label=f"Cluster {c} (n={mask.sum()})",
        )
    ax.set_xlabel(r"$T_m$ (K)", fontsize=10)
    ax.set_ylabel(r"$k$ (W/m·K)", fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig("fig10_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig10 saved")

print("\nAll figures saved.")
print("fig1_pred_vs_actual.png")
print("fig2_rmse.png")
print("fig3_r2.png")
print("fig4_gpr_uncertainty.png")
print("fig5_calibration.png")
print("fig6_uncertainty_crate.png")
print("fig7_shap.png")
print("fig8_topsis_dist.png")
print("fig9_rank_shift.png")
print("fig10_clusters.png")
