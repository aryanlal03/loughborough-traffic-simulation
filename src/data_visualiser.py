"""
NOTE: Code references at end of file
"""


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# constants for time period
SIM_START_HOUR = 7
SIM_END_HOUR   = 18

def validate_and_visualize(pivot_pred: pd.DataFrame,
                           df_raw: pd.DataFrame) -> None:
    """Draw five standard validation charts + RMSE, r, GEH summary."""

    # map edge id to count point id
    if "count_point_id" in df_raw.columns:
        edge_to_cp = (df_raw[["edge_id", "count_point_id"]]
                      .drop_duplicates("edge_id")
                      .set_index("edge_id")["count_point_id"]
                      .astype(str)
                      .to_dict())
    else:
        edge_to_cp = {}

    # prepare observed & predicted pivot tables
    pivot_obs = (df_raw
                 .groupby(["edge_id", "hour"])["all_motor_vehicles"]
                 .mean()
                 .unstack(fill_value=0)
                 .reindex(columns=range(SIM_START_HOUR, SIM_END_HOUR + 1),
                          fill_value=0))

    common_edges = pivot_pred.index.intersection(pivot_obs.index)
    pivot_pred   = pivot_pred.loc[common_edges]
    pivot_obs    = pivot_obs.loc[common_edges]

    # flatten vectors for metrics
    obs_values  = pivot_obs.to_numpy().flatten()
    pred_values = pivot_pred.to_numpy().flatten()

    scatter_diagnostics_visualize(obs_values, pred_values)

    rmse_all = np.sqrt(np.mean((pred_values - obs_values) ** 2))
    corr     = np.corrcoef(pred_values, obs_values)[0, 1]

    # function definition from [3]
    def geh(p, o):
        return np.sqrt(2 * (p - o) ** 2 / (p + o)) if (p + o) else 0

    geh_vals     = np.fromiter((geh(p, o) for p, o in zip(pred_values, obs_values)), float)
    geh_good_pct = (geh_vals < 5).mean() * 100
    print(f"Validation metrics: RMSE={rmse_all:.2f}  r={corr:.3f}  GEH<5={geh_good_pct:.1f}%")

    # flows per count-point graph
    edges      = list(common_edges)
    num_edges  = len(edges)
    cols       = 5
    rows       = int(np.ceil(num_edges / cols))

    plt.figure(figsize=(cols * 3, rows * 2.5))
    for idx, edge in enumerate(edges):
        cp = edge_to_cp.get(edge, edge[:8])
        obs_s = pivot_obs.loc[edge]
        pre_s = pivot_pred.loc[edge]

        ax = plt.subplot(rows, cols, idx + 1)
        ax.plot(obs_s.index, obs_s.values, color="black", label="Observed")
        ax.plot(pre_s.index, pre_s.values, color="red", ls="--", label="Predicted")
        ax.set_title(f"Count Pt {cp}", fontsize=8)
        ax.set_xlabel("Hour"); ax.set_ylabel("Flow (veh/h)")
        ax.set_xticks(range(SIM_START_HOUR, SIM_END_HOUR + 1, 2))
        ax.tick_params(axis="both", labelsize=7)
        ax.legend(fontsize=6)

    plt.suptitle("Observed vs Predicted Flows per Count-Point", fontsize=11)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig("flows_per_edge.png"); plt.close()
    print(" flows_per_edge.png saved")

    # scatter graph of observed vs predicted for all hours
    plt.figure(figsize=(5, 5))
    plt.scatter(obs_values, pred_values, s=10, alpha=.6)
    lim = max(obs_values.max(), pred_values.max())
    plt.plot([0, lim], [0, lim], 'r--')
    plt.xlabel("Observed"); plt.ylabel("Predicted")
    plt.title("Observed vs Predicted (all edge-hours)")
    plt.tight_layout(); plt.savefig("obs_vs_pred_scatter.png"); plt.close()

    # heat-map of prediction error
    error_mat = (pivot_pred - pivot_obs).to_numpy()
    y_labels  = [edge_to_cp.get(e, e[:8]) for e in edges]

    plt.figure(figsize=(7, 5))
    im = plt.imshow(error_mat, aspect='auto', cmap='coolwarm', vmin=-500, vmax=500)
    plt.colorbar(im, label="Pred – Obs  (veh/h)")
    plt.xticks(ticks=np.arange(len(pivot_pred.columns)),
               labels=pivot_pred.columns, fontsize=8)
    plt.yticks(ticks=np.arange(len(edges)), labels=y_labels, fontsize=6)
    plt.xlabel("Hour of Day"); plt.ylabel("Count Point ID")
    plt.title("Heat-map of Prediction Error")
    plt.tight_layout(); plt.savefig("error_heatmap.png"); plt.close()
    print("error_heatmap.png updated")

    #  histogram of errors measured in vehicles per hour
    plt.figure(figsize=(5, 3))
    plt.hist(pred_values - obs_values, bins=20, color="grey", edgecolor="black")
    plt.axvline(0, color="red", ls="--")
    plt.xlabel("Pred – Obs  (veh/h)"); plt.ylabel("Freq")
    plt.title("Distribution of Prediction Errors")
    plt.tight_layout(); plt.savefig("error_histogram.png"); plt.close()

    # network overall trend
    tot_obs  = pivot_obs.sum(axis=0)
    tot_pred = pivot_pred.sum(axis=0)

    plt.figure(figsize=(7, 4))
    plt.plot(tot_obs.index,  tot_obs.values,  label="Observed",  c="black")
    plt.plot(tot_pred.index, tot_pred.values, label="Predicted", c="red", ls="--")
    plt.xlabel("Hour"); plt.ylabel("Veh/h")
    plt.title("Network-Total Traffic Trend")
    plt.legend(); plt.tight_layout(); plt.savefig("aggregate_trends.png"); plt.close()


def compare_models_visualize(pivot_gbm: pd.DataFrame,
                             pivot_star: pd.DataFrame,
                             df_raw: pd.DataFrame) -> None:
    """Overlay GBM, STARIMA and observed totals on one time-series graph."""
    pivot_obs = (df_raw
                 .groupby(["edge_id", "hour"])["all_motor_vehicles"]
                 .mean()
                 .unstack(fill_value=0))

    obs_tot = pivot_obs.sum(axis=0)
    obs_tot = obs_tot.reindex(range(SIM_START_HOUR,
                                    SIM_END_HOUR + 1), fill_value=0)

    gbm_tot = pivot_gbm.sum(axis=0)
    star_tot = pivot_star.sum(axis=0)

    # model comparison: STARIMA vs GBM
    plt.figure(figsize=(6,3))
    plt.plot(obs_tot.index,  obs_tot.values,  label="Observed",  color="black")
    plt.plot(gbm_tot.index,  gbm_tot.values,  label="GBM",       color="red",   ls="--")
    plt.plot(star_tot.index, star_tot.values, label="STARIMA",   color="blue",  ls=":")
    plt.xlabel("Hour"); plt.ylabel("Veh/hr")
    plt.title("Network-Total Flow: Observed vs GBM vs STARIMA")
    plt.legend()
    plt.tight_layout()
    plt.savefig("model_comparison_total.png")
    plt.close()
    print("Saved plot: model_comparison_total.png")

    # scatter graph for STARIMA
    obs_vals  = df_raw.groupby(["edge_id","hour"])["all_motor_vehicles"]\
                      .mean().unstack(fill_value=0).values.flatten()
    star_vals = pivot_star.values.flatten()

    plt.figure(figsize=(4,4))
    plt.scatter(obs_vals, star_vals, alpha=.5, s=8)
    lim = max(obs_vals.max(), star_vals.max())
    plt.plot([0,lim],[0,lim],'k--')
    plt.xlabel("Observed"); plt.ylabel("STARIMA pred")
    plt.title("STARIMA vs Observed (edge-hour)")
    plt.tight_layout()
    plt.savefig("starima_scatter.png")
    plt.close()
    print("Saved plot: starima_scatter.png")


def scatter_diagnostics_visualize(obs_vals: np.ndarray,
                                  pred_vals: np.ndarray,
                                  ) -> None:
    """
    Two scatter graphs: Predicted vs Obs and Residual vs Predicted.
    """
    # metrics: r = pearson correlation coefficient[2], resid = residual, rmse = root mean squared error
    r, _   = pearsonr(obs_vals, pred_vals)
    resid  = pred_vals - obs_vals
    rmse   = np.sqrt(np.mean(resid ** 2))

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))

    # predicted vs observed
    ax0 = ax[0]
    ax0.scatter(pred_vals, obs_vals, s=18, alpha=.6, edgecolors="none")
    lim = [0, max(pred_vals.max(), obs_vals.max()) * 1.05]
    ax0.plot(lim, lim, "k--", lw=1)
    ax0.set_xlim(lim); ax0.set_ylim(lim)
    ax0.set_xlabel("Predicted"); ax0.set_ylabel("Observed")
    ax0.set_title(f"Predicted vs Observed\nPearson r = {r:.3f}")

    # residuals vs predicted
    ax1 = ax[1]
    ax1.scatter(pred_vals, resid, s=18, alpha=.6, edgecolors="none")
    ax1.axhline(0, color="k", ls="--", lw=1)
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("Residual (Pred − Obs)")
    ax1.set_title(f"Residuals (RMSE = {rmse:.1f})")

    plt.tight_layout()
    plt.savefig("scatter_diagnostics.png")
    plt.close()
    print("saved scatter_diagnostics.png")


# Code References
# -------------------------------------------------
# [1] Matplotlib Pyplot tutorial – https://matplotlib.org/stable/tutorials/pyplot.html
# [2] SciPy pearsonr – https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html
# [3] GEH statistic – https://assets.publishing.service.gov.uk/media/67ed0e54e9c76fa33048c634/tag-m3-1-highway-assignment-modelling.pdf
