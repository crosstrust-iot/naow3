import sys
import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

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
    df["log_dev"] = np.log1p(df["dev_integrations"])
    df["log_maa"] = np.log1p(df["monthly_active_addresses"])
    return df


def estimate_network_effects(df: pd.DataFrame) -> dict:
    panel = df.copy()
    panel["lag_tvl"] = panel.groupby("protocol")["log_tvl"].shift(1)
    panel["lag_dev"] = panel.groupby("protocol")["log_dev"].shift(1)
    panel["lag_maa"] = panel.groupby("protocol")["log_maa"].shift(1)
    panel = panel.dropna(subset=["lag_tvl", "lag_dev", "lag_maa"])

    panel["protocol_id"] = pd.Categorical(panel["protocol"]).codes
    panel["time_id"] = pd.Categorical(panel["month"]).codes
    panel = panel.set_index(["protocol_id", "time_id"])

    dep = panel["log_tvl"]
    exog = sm.add_constant(panel[["lag_tvl", "lag_dev", "lag_maa", "gl_index"]])

    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)

    return {
        "liquidity_persistence": result.params.get("lag_tvl", np.nan),
        "developer_effect": result.params.get("lag_dev", np.nan),
        "user_effect": result.params.get("lag_maa", np.nan),
        "governance_effect": result.params.get("gl_index", np.nan),
        "r2": result.rsquared,
        "result": result,
    }


def estimate_user_retention(df: pd.DataFrame) -> pd.DataFrame:
    if "monthly_active_addresses" not in df.columns:
        return pd.DataFrame()

    df = df.sort_values(["protocol", "month"])
    df["lag_maa"] = df.groupby("protocol")["monthly_active_addresses"].shift(1)
    df["user_growth_ratio"] = df["monthly_active_addresses"] / df["lag_maa"].replace(0, np.nan)
    df["user_growth_ratio"] = df["user_growth_ratio"].clip(0, 3)

    retention_by_protocol = df.groupby("protocol").agg(
        mean_growth_ratio=("user_growth_ratio", "mean"),
        std_growth_ratio=("user_growth_ratio", "std"),
        mean_gl=("gl_index", "mean"),
    ).reset_index()

    return retention_by_protocol


def ecosystem_lock_in_analysis(df: pd.DataFrame) -> dict:
    if len(df["protocol"].unique()) < 3:
        return {}

    protocol_stats = df.groupby("protocol").agg(
        mean_tvl=("tvl_usd", "mean"),
        mean_dev=("dev_integrations", "mean"),
        mean_gl=("gl_index", "mean"),
        mean_maa=("monthly_active_addresses", "mean"),
    ).reset_index()

    from scipy.stats import pearsonr

    results = {}
    pairs = [
        ("mean_tvl", "mean_dev", "tvl_dev"),
        ("mean_tvl", "mean_gl", "tvl_gl"),
        ("mean_dev", "mean_gl", "dev_gl"),
        ("mean_tvl", "mean_maa", "tvl_users"),
    ]

    for col1, col2, label in pairs:
        if col1 in protocol_stats.columns and col2 in protocol_stats.columns:
            valid = protocol_stats[[col1, col2]].dropna()
            if len(valid) >= 3:
                r, p = pearsonr(valid[col1], valid[col2])
                results[label] = {"correlation": r, "p_value": p}

    return results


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
    print("Ecosystem Orchestration Model")
    print("=" * 60)

    print("\n1. Network Effects Estimation (VAR-style)")
    ne = estimate_network_effects(df)
    print(f"   Liquidity persistence: {ne['liquidity_persistence']:.4f}")
    print(f"   Developer effect:      {ne['developer_effect']:.4f}")
    print(f"   User effect:           {ne['user_effect']:.4f}")
    print(f"   Governance effect:     {ne['governance_effect']:.4f}")
    print(f"   R-squared:             {ne['r2']:.4f}")

    print("\n2. User Retention by Protocol")
    retention = estimate_user_retention(df)
    if not retention.empty:
        for _, row in retention.iterrows():
            print(f"   {row['protocol']}: growth_ratio={row['mean_growth_ratio']:.3f}, GL={row['mean_gl']:.3f}")

    print("\n3. Ecosystem Lock-in Analysis")
    lockin = ecosystem_lock_in_analysis(df)
    for label, stats in lockin.items():
        print(f"   {label}: r={stats['correlation']:.3f} (p={stats['p_value']:.4f})")

    out_dir = OUTPUT_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    ne_clean = {k: v for k, v in ne.items() if k != "result"}
    pd.DataFrame([ne_clean]).to_csv(out_dir / "network_effects_estimates.csv", index=False)

    if not retention.empty:
        retention.to_csv(out_dir / "user_retention_by_protocol.csv", index=False)

    if lockin:
        pd.DataFrame(lockin).T.to_csv(out_dir / "ecosystem_lockin.csv")

    with open(out_dir / "network_effects_regression.txt", "w") as f:
        f.write(str(ne["result"].summary))

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
