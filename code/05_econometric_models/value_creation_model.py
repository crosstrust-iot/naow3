import sys
import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR


def load_panel(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["log_tvl"] = np.log1p(df["tvl_usd"])
    df["log_volume"] = np.log1p(df["daily_volume_usd"])
    df["log_dev"] = np.log1p(df["dev_integrations"])
    return df


def estimate_value_creation(df: pd.DataFrame) -> dict:
    panel = df.copy()
    panel["protocol_id"] = pd.Categorical(panel["protocol"]).codes
    panel["time_id"] = pd.Categorical(panel["month"]).codes

    panel["L_D_interaction"] = panel["log_tvl"] * panel["log_dev"]
    panel["D_G_interaction"] = panel["log_dev"] * panel["gl_index"]

    panel = panel.set_index(["protocol_id", "time_id"])

    dep = panel["log_volume"]
    exog = sm.add_constant(panel[[
        "log_tvl", "log_dev", "gl_index",
        "L_D_interaction", "D_G_interaction",
    ]])

    model = PanelOLS(dep, exog, entity_effects=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)

    return {
        "beta_L": result.params.get("log_tvl", np.nan),
        "beta_D": result.params.get("log_dev", np.nan),
        "beta_G": result.params.get("gl_index", np.nan),
        "theta_LD": result.params.get("L_D_interaction", np.nan),
        "lambda_DG": result.params.get("D_G_interaction", np.nan),
        "se_L": result.std_errors.get("log_tvl", np.nan),
        "se_D": result.std_errors.get("log_dev", np.nan),
        "se_G": result.std_errors.get("gl_index", np.nan),
        "se_theta": result.std_errors.get("L_D_interaction", np.nan),
        "se_lambda": result.std_errors.get("D_G_interaction", np.nan),
        "p_theta": result.pvalues.get("L_D_interaction", np.nan),
        "p_lambda": result.pvalues.get("D_G_interaction", np.nan),
        "r2": result.rsquared,
        "nobs": result.nobs,
        "result": result,
    }


def test_supermodularity(df: pd.DataFrame, estimates: dict) -> dict:
    theta = estimates["theta_LD"]
    p_theta = estimates["p_theta"]
    lam = estimates["lambda_DG"]
    p_lambda = estimates["p_lambda"]

    return {
        "supermodular_LD": theta > 0 and p_theta < 0.05,
        "supermodular_DG": lam > 0 and p_lambda < 0.05,
        "theta_LD": theta,
        "lambda_DG": lam,
        "p_theta": p_theta,
        "p_lambda": p_lambda,
    }


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel(panel_file)
    if df.empty:
        print("Empty panel data.")
        return

    print(f"Loaded {len(df)} observations")
    print("=" * 60)
    print("Value Creation Model (Equation 1)")
    print("V_i(t) = aL^b + gD^d + eG^z + theta*L*D + lambda*D*G")
    print("=" * 60)

    estimates = estimate_value_creation(df)

    print(f"\nParameter Estimates:")
    print(f"  beta (Liquidity):     {estimates['beta_L']:.4f} (SE={estimates['se_L']:.4f})")
    print(f"  delta (Developer):    {estimates['beta_D']:.4f} (SE={estimates['se_D']:.4f})")
    print(f"  zeta (Governance):    {estimates['beta_G']:.4f} (SE={estimates['se_G']:.4f})")
    print(f"  theta (L*D):          {estimates['theta_LD']:.4f} (SE={estimates['se_theta']:.4f}, p={estimates['p_theta']:.4f})")
    print(f"  lambda (D*G):         {estimates['lambda_DG']:.4f} (SE={estimates['se_lambda']:.4f}, p={estimates['p_lambda']:.4f})")
    print(f"  R-squared:            {estimates['r2']:.4f}")

    supermod = test_supermodularity(df, estimates)
    print(f"\nSupermodularity Tests:")
    print(f"  L*D complementarity: {supermod['supermodular_LD']}")
    print(f"  D*G complementarity: {supermod['supermodular_DG']}")

    out_dir = OUTPUT_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {k: v for k, v in estimates.items() if k != "result"}
    res.update(supermod)
    pd.DataFrame([res]).to_csv(out_dir / "value_creation_estimates.csv", index=False)

    with open(out_dir / "value_creation_regression.txt", "w") as f:
        f.write(str(estimates["result"].summary))

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
