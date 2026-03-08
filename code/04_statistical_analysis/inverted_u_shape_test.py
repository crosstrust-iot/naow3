import sys
import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR, GL_WEIGHTS


def load_panel(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["gl_index"] = (
        GL_WEIGHTS["pf"] * df["pf_i"]
        + GL_WEIGHTS["rc"] * df["rc_i"]
        + GL_WEIGHTS["mr"] * df["mr_i"]
        + GL_WEIGHTS["dq"] * df["dq_i"]
        + GL_WEIGHTS["ol"] * df["ol_i"]
    )
    df["log_tvl"] = np.log1p(df["tvl_usd"])
    df["log_chains"] = np.log1p(df["chains_supported"])
    df["decentralization_sq"] = df["decentralization_index"] ** 2
    return df


def step1_quadratic_significance(df: pd.DataFrame) -> dict:
    panel = df.copy()
    panel["protocol_id"] = pd.Categorical(panel["protocol"]).codes
    panel["time_id"] = pd.Categorical(panel["month"]).codes
    panel = panel.set_index(["protocol_id", "time_id"])

    dep = panel["log_tvl"]
    exog = sm.add_constant(panel[["decentralization_index", "decentralization_sq", "log_chains"]])

    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)

    beta1 = result.params["decentralization_index"]
    beta2 = result.params["decentralization_sq"]
    se1 = result.std_errors["decentralization_index"]
    se2 = result.std_errors["decentralization_sq"]
    p1 = result.pvalues["decentralization_index"]
    p2 = result.pvalues["decentralization_sq"]

    inflection = -beta1 / (2 * beta2) if beta2 != 0 else np.nan

    return {
        "beta1": beta1, "se1": se1, "p1": p1,
        "beta2": beta2, "se2": se2, "p2": p2,
        "inflection_point": inflection,
        "r2": result.rsquared,
        "result": result,
    }


def step2_slopes_at_extremes(df: pd.DataFrame, beta1: float, beta2: float,
                              se1: float, se2: float, cov_b1_b2: float,
                              n_entities: int, n_periods: int) -> dict:
    x_min = df["decentralization_index"].min()
    x_max = df["decentralization_index"].max()
    k = 4
    dof = len(df) - n_entities - n_periods - k + 1

    slope_min = beta1 + 2 * beta2 * x_min
    se_slope_min = np.sqrt(se1**2 + (2 * x_min)**2 * se2**2 + 2 * (2 * x_min) * cov_b1_b2)
    t_min = slope_min / se_slope_min
    p_min = 2 * (1 - sp_stats.t.cdf(abs(t_min), df=dof))

    slope_max = beta1 + 2 * beta2 * x_max
    se_slope_max = np.sqrt(se1**2 + (2 * x_max)**2 * se2**2 + 2 * (2 * x_max) * cov_b1_b2)
    t_max = slope_max / se_slope_max
    p_max = 2 * (1 - sp_stats.t.cdf(abs(t_max), df=dof))

    return {
        "x_min": x_min, "slope_at_min": slope_min, "t_min": t_min, "p_min": p_min,
        "x_max": x_max, "slope_at_max": slope_max, "t_max": t_max, "p_max": p_max,
        "ascending_confirmed": slope_min > 0 and p_min < 0.05,
        "descending_confirmed": slope_max < 0 and p_max < 0.05,
        "dof": dof,
    }


def step3_lind_mehlum_test(beta1: float, beta2: float, se1: float, se2: float,
                            cov_b1_b2: float, x_min: float, x_max: float,
                            n: int, n_entities: int, n_periods: int) -> dict:
    k = 4
    dof = n - n_entities - n_periods - k + 1

    slope_lower = beta1 + 2 * beta2 * x_min
    se_lower = np.sqrt(se1**2 + (2 * x_min)**2 * se2**2 + 2 * (2 * x_min) * cov_b1_b2)
    t_lower = slope_lower / se_lower

    slope_upper = beta1 + 2 * beta2 * x_max
    se_upper = np.sqrt(se1**2 + (2 * x_max)**2 * se2**2 + 2 * (2 * x_max) * cov_b1_b2)
    t_upper = -slope_upper / se_upper

    t_composite = min(t_lower, t_upper)
    p_composite = 1 - sp_stats.t.cdf(t_composite, df=dof)

    inflection = -beta1 / (2 * beta2)
    d_db1 = -1.0 / (2 * beta2)
    d_db2 = beta1 / (2 * beta2**2)
    delta_method_var = (d_db1**2 * se1**2 + d_db2**2 * se2**2
                        + 2 * d_db1 * d_db2 * cov_b1_b2)
    delta_se = np.sqrt(abs(delta_method_var))

    fieller_lower = inflection - 1.96 * delta_se
    fieller_upper = inflection + 1.96 * delta_se

    return {
        "t_composite": t_composite,
        "p_composite": p_composite,
        "inverted_u_confirmed": p_composite < 0.05,
        "inflection_point": inflection,
        "fieller_ci_lower": fieller_lower,
        "fieller_ci_upper": fieller_upper,
        "within_data_range": x_min < inflection < x_max,
        "dof": dof,
    }


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel(panel_file)
    if df.empty or "decentralization_index" not in df.columns:
        print("Panel data missing or lacks 'decentralization_index' column.")
        return

    print(f"Loaded {len(df)} observations")
    print("=" * 70)
    print("Inverted U-Shape Validation Protocol")
    print("Haans et al. (2016) + Lind & Mehlum (2010)")
    print("=" * 70)

    print("\n--- Step 1: Quadratic Term Significance ---")
    s1 = step1_quadratic_significance(df)
    print(f"  beta1 (linear):    {s1['beta1']:.4f} (SE={s1['se1']:.4f}, p={s1['p1']:.4f})")
    print(f"  beta2 (quadratic): {s1['beta2']:.4f} (SE={s1['se2']:.4f}, p={s1['p2']:.4f})")
    print(f"  Inflection point:  {s1['inflection_point']:.4f}")
    print(f"  R-squared:         {s1['r2']:.4f}")

    result = s1["result"]
    vcov = result.cov
    cov_b1_b2 = vcov.loc["decentralization_index", "decentralization_sq"]

    print("\n--- Step 2: Slopes at Extremes ---")
    n_entities = df["protocol"].nunique()
    n_periods = df["month"].nunique()
    s2 = step2_slopes_at_extremes(df, s1["beta1"], s1["beta2"], s1["se1"], s1["se2"],
                                   cov_b1_b2, n_entities, n_periods)
    print(f"  At x_min={s2['x_min']:.2f}: slope={s2['slope_at_min']:.4f} (t={s2['t_min']:.2f}, p={s2['p_min']:.4f})")
    print(f"  At x_max={s2['x_max']:.2f}: slope={s2['slope_at_max']:.4f} (t={s2['t_max']:.2f}, p={s2['p_max']:.4f})")
    print(f"  Ascending at low values: {s2['ascending_confirmed']}")
    print(f"  Descending at high values: {s2['descending_confirmed']}")

    print("\n--- Step 3: Lind & Mehlum (2010) Formal Test ---")
    s3 = step3_lind_mehlum_test(
        s1["beta1"], s1["beta2"], s1["se1"], s1["se2"],
        cov_b1_b2, s2["x_min"], s2["x_max"], len(df), n_entities, n_periods,
    )
    print(f"  Composite t-statistic: {s3['t_composite']:.2f}")
    print(f"  p-value:               {s3['p_composite']:.6f}")
    print(f"  Inverted U confirmed:  {s3['inverted_u_confirmed']}")
    print(f"  Inflection point:      {s3['inflection_point']:.4f}")
    print(f"  Fieller 95% CI:        [{s3['fieller_ci_lower']:.4f}, {s3['fieller_ci_upper']:.4f}]")
    print(f"  Within data range:     {s3['within_data_range']}")

    out_dir = OUTPUT_DIR / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"step1": s1, "step2": s2, "step3": s3}
    for step_name, step_data in results.items():
        clean = {k: v for k, v in step_data.items() if k != "result"}
        pd.DataFrame([clean]).to_csv(out_dir / f"u_shape_{step_name}.csv", index=False)

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
