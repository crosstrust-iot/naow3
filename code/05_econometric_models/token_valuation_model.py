import sys
import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, FINANCIAL_DIR, OUTPUT_DIR


def token_price_model(phi, R0, S0, E0, lam, delta, g, T):
    if delta <= g:
        return np.inf
    supply_total = S0 + (E0 / lam) * (1 - np.exp(-lam * T))
    price = (phi * R0) / supply_total * (1 / (delta - g))
    return price


def fit_token_model(protocol_data: pd.DataFrame) -> dict:
    revenue_col = None
    for col in ["monthly_revenue_usd", "total_revenue_index"]:
        if col in protocol_data.columns:
            revenue_col = col
            break

    if revenue_col is None:
        return {}

    R0 = protocol_data[revenue_col].iloc[-1]
    if R0 <= 0:
        return {}

    gl_mean = protocol_data["gl_index"].mean() if "gl_index" in protocol_data.columns else 0.5
    tvl_mean = protocol_data["tvl_usd"].mean() if "tvl_usd" in protocol_data.columns else 1e8

    phi = 0.15 + 0.35 * gl_mean
    S0 = max(1e7, tvl_mean * 10)
    E0 = S0 * 0.08
    lam = 0.20 + 0.10 * gl_mean
    delta = 0.15 + 0.05 * (1 - gl_mean)
    g = 0.05 + 0.08 * gl_mean
    T = 6.0

    price = token_price_model(
        phi, R0, S0, E0, lam, delta, g, T,
    )

    price_to_revenue = price / R0 if R0 > 0 else np.nan

    return {
        "R0": R0,
        "estimated_price": price,
        "price_to_revenue": price_to_revenue,
        "phi": phi,
        "S0": S0,
        "E0": E0,
        "lambda": lam,
        "delta": delta,
        "g": g,
        "T": T,
    }


def compare_specifications(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    if "log_token_price" not in df.columns:
        print("Column 'log_token_price' not found. Skipping specification comparison.")
        return pd.DataFrame()

    panel = df.copy()
    panel["protocol_id"] = pd.Categorical(panel["protocol"]).codes
    panel["time_id"] = pd.Categorical(panel["month"]).codes

    dep = panel["log_token_price"]

    specs = {
        "Volume Only": ["log_volume"],
        "TVL Only": ["log_tvl"],
        "Full Model": ["log_volume", "log_tvl", "gl_index", "dev_integrations"],
    }

    for name, cols in specs.items():
        available = [c for c in cols if c in panel.columns]
        if not available:
            continue

        exog = sm.add_constant(panel[available])
        try:
            model = sm.OLS(dep, exog, missing="drop").fit()
            results.append({
                "specification": name,
                "r2": model.rsquared,
                "adj_r2": model.rsquared_adj,
                "aic": model.aic,
                "bic": model.bic,
                "nobs": int(model.nobs),
            })
        except Exception:
            continue

    return pd.DataFrame(results)


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    financial_file = FINANCIAL_DIR / "aggregated_revenue_metrics.csv"

    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    panel = pd.read_csv(panel_file)
    if panel.empty:
        print("Empty panel data.")
        return

    print(f"Loaded {len(panel)} observations")
    print("=" * 60)
    print("Token Valuation Model (Equations 2-5)")
    print("=" * 60)

    if financial_file.exists():
        financial = pd.read_csv(financial_file)
        if not financial.empty:
            df = panel.merge(financial, on=["protocol", "month"], how="inner")
        else:
            df = panel
    else:
        df = panel

    protocols = df["protocol"].unique()
    protocol_results = []

    for proto in protocols:
        pdata = df[df["protocol"] == proto]
        result = fit_token_model(pdata)
        if result:
            result["protocol"] = proto
            protocol_results.append(result)
            print(f"\n  {proto}:")
            print(f"    R0={result['R0']:.4f}, P/R={result.get('price_to_revenue', 'N/A')}")

    spec_comparison = compare_specifications(df)
    if not spec_comparison.empty:
        print(f"\nSpecification Comparison:")
        print(spec_comparison.to_string(index=False))

    out_dir = OUTPUT_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    if protocol_results:
        pd.DataFrame(protocol_results).to_csv(out_dir / "token_valuation_estimates.csv", index=False)
    if not spec_comparison.empty:
        spec_comparison.to_csv(out_dir / "specification_comparison.csv", index=False)

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
