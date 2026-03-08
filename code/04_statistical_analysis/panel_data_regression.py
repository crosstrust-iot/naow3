import sys
import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from linearmodels.iv import IV2SLS
from scipy import stats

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
    df["log_volume"] = np.log1p(df["daily_volume_usd"])
    df["log_chains"] = np.log1p(df["chains_supported"])
    return df


def prepare_panel_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["protocol_id"] = pd.Categorical(df["protocol"]).codes
    df["time_id"] = pd.Categorical(df["month"]).codes
    df = df.set_index(["protocol_id", "time_id"])
    return df


def model1_traditional(df: pd.DataFrame) -> dict:
    panel = prepare_panel_index(df)
    dep = panel["log_tvl"]
    exog_cols = ["participation_rate", "proposal_success_rate", "token_gini",
                 "log_chains", "security_incidents_lag",
                 "btc_return", "protocol_age_months"]

    available = [c for c in exog_cols if c in panel.columns]
    exog = sm.add_constant(panel[available])
    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)
    return {
        "name": "Model 1: Traditional Metrics",
        "result": result,
        "r2": result.rsquared,
        "f_stat": result.f_statistic.stat,
        "f_pval": result.f_statistic.pval,
        "nobs": result.nobs,
    }


def model2_multidimensional(df: pd.DataFrame) -> dict:
    panel = prepare_panel_index(df)
    dep = panel["log_tvl"]
    exog_cols = ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i",
                 "log_chains", "security_incidents_lag",
                 "btc_return", "protocol_age_months"]

    available = [c for c in exog_cols if c in panel.columns]
    exog = sm.add_constant(panel[available])
    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)
    return {
        "name": "Model 2: Multi-Dimensional GL",
        "result": result,
        "r2": result.rsquared,
        "f_stat": result.f_statistic.stat,
        "f_pval": result.f_statistic.pval,
        "nobs": result.nobs,
    }


def model3_interactions(df: pd.DataFrame) -> dict:
    panel = prepare_panel_index(df).copy()
    panel["rc_x_mr"] = panel["rc_i"] * panel["mr_i"]
    panel["pf_x_low_rc"] = panel["pf_i"] * (panel["rc_i"] < panel["rc_i"].median()).astype(float)
    panel["dq_x_ol"] = panel["dq_i"] * panel["ol_i"]

    dep = panel["log_tvl"]
    exog_cols = ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i",
                 "rc_x_mr", "pf_x_low_rc", "dq_x_ol",
                 "log_chains", "security_incidents_lag",
                 "btc_return", "protocol_age_months"]

    available = [c for c in exog_cols if c in panel.columns]
    exog = sm.add_constant(panel[available])
    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)
    return {
        "name": "Model 3: With Interactions",
        "result": result,
        "r2": result.rsquared,
        "f_stat": result.f_statistic.stat,
        "f_pval": result.f_statistic.pval,
        "nobs": result.nobs,
    }


def iv_analysis(df: pd.DataFrame) -> dict:
    panel = prepare_panel_index(df).copy()

    if "token_dist_plan" not in panel.columns:
        print("IV analysis requires 'token_dist_plan' column as instrument. Skipping.")
        return {}

    dep = panel["log_tvl"]
    endog = panel[["gl_index"]]
    exog = panel[["log_chains", "btc_return"]].copy()
    exog = sm.add_constant(exog)
    instruments = panel[["token_dist_plan"]]

    iv_model = IV2SLS(dep, exog, endog, instruments)
    result = iv_model.fit(cov_type="robust")

    first_stage_f = result.first_stage.diagnostics["f.stat"].iloc[0]

    return {
        "name": "IV: 2SLS with token distribution instrument",
        "result": result,
        "first_stage_f": first_stage_f,
    }


def did_stargate(df: pd.DataFrame) -> dict:
    df = df.copy()
    stargate_date = "2023-11"
    df["post_stargate"] = (df["month"] >= stargate_date).astype(int)
    df["high_gl"] = (df["gl_index"] >= 0.60).astype(int)
    df["did_term"] = df["post_stargate"] * df["high_gl"]

    panel = prepare_panel_index(df)
    dep = panel["log_tvl"]
    exog = panel[["post_stargate", "high_gl", "did_term", "log_chains"]].copy()
    exog = sm.add_constant(exog)

    model = PanelOLS(dep, exog, entity_effects=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)

    return {
        "name": "DID: Stargate Acquisition Shock",
        "result": result,
        "did_coefficient": result.params.get("did_term", np.nan),
        "did_pvalue": result.pvalues.get("did_term", np.nan),
    }


def format_results(models: list[dict]) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append("Hierarchical Regression: Traditional vs Multi-Dimensional GL Framework")
    lines.append("Dependent Variable: Log(TVL)")
    lines.append("=" * 80)

    for m in models:
        if not m:
            continue
        lines.append(f"\n--- {m['name']} ---")
        if "result" in m:
            lines.append(str(m["result"].summary))
        if "r2" in m:
            lines.append(f"Adjusted R-squared: {m['r2']:.4f}")
        if "f_stat" in m:
            lines.append(f"F-statistic: {m['f_stat']:.2f} (p={m.get('f_pval', 'N/A')})")
        if "first_stage_f" in m:
            lines.append(f"First-stage F: {m['first_stage_f']:.2f}")
        if "did_coefficient" in m:
            lines.append(f"DID coefficient: {m['did_coefficient']:.4f} (p={m['did_pvalue']:.4f})")

    return "\n".join(lines)


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel(panel_file)
    if df.empty:
        print("Empty panel data. Please populate with actual data.")
        return

    print(f"Loaded {len(df)} observations across {df['protocol'].nunique()} protocols")

    m1 = model1_traditional(df)
    m2 = model2_multidimensional(df)
    m3 = model3_interactions(df)
    iv = iv_analysis(df)
    did = did_stargate(df)

    report = format_results([m1, m2, m3, iv, did])

    out_dir = OUTPUT_DIR / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "panel_regression_results.txt", "w") as f:
        f.write(report)

    print(report)
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
