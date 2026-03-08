import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR, GL_WEIGHTS


def load_panel_data(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    required = ["protocol", "month", "pf_i", "rc_i", "mr_i", "dq_i", "ol_i"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def compute_gl_index(df: pd.DataFrame) -> pd.DataFrame:
    df["gl_index_computed"] = (
        GL_WEIGHTS["pf"] * df["pf_i"]
        + GL_WEIGHTS["rc"] * df["rc_i"]
        + GL_WEIGHTS["mr"] * df["mr_i"]
        + GL_WEIGHTS["dq"] * df["dq_i"]
        + GL_WEIGHTS["ol"] * df["ol_i"]
    )
    return df


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    gl_cols = ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i", "gl_index_computed"]
    perf_cols = ["tvl_usd", "daily_volume_usd", "dev_integrations"]

    available_cols = [c for c in gl_cols + perf_cols if c in df.columns]
    corr = df[available_cols].corr()
    return corr


def compute_construct_validity(df: pd.DataFrame) -> dict:
    gl_cols = ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i"]
    available = [c for c in gl_cols if c in df.columns]

    if len(available) < 2:
        return {}

    inter_corr = df[available].corr()
    n_items = len(available)
    off_diag = inter_corr.values[np.triu_indices(n_items, k=1)]
    mean_inter_corr = np.mean(off_diag)

    from sklearn.decomposition import FactorAnalysis
    from sklearn.preprocessing import StandardScaler
    items = df[available].dropna()
    items_std = StandardScaler().fit_transform(items)
    fa = FactorAnalysis(n_components=1, random_state=42)
    fa.fit(items_std)
    loadings = pd.Series(fa.components_[0], index=available)
    ave = (loadings ** 2).mean()
    cr = (np.abs(loadings).sum() ** 2) / (np.abs(loadings).sum() ** 2 + fa.noise_variance_.sum())

    return {
        "AVE": ave,
        "CR": cr,
        "mean_inter_item_correlation": mean_inter_corr,
        "component_loadings": loadings.to_dict(),
        "inter_construct_correlations": inter_corr.to_dict(),
    }


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel_data(panel_file)
    if df.empty:
        print("Empty panel data. Please populate with actual data.")
        return

    print(f"Loaded {len(df)} observations")

    df = compute_gl_index(df)

    corr = compute_correlation_matrix(df)
    validity = compute_construct_validity(df)

    out_dir = OUTPUT_DIR / "governance"
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "panel_with_gl_index.csv", index=False)
    corr.to_csv(out_dir / "correlation_matrix.csv")

    if validity:
        print(f"\nConstruct Validity:")
        print(f"  AVE: {validity['AVE']:.4f}")
        print(f"  CR: {validity['CR']:.4f}")
        print(f"  Component loadings: {validity['component_loadings']}")

    protocol_gl = df.groupby("protocol")["gl_index_computed"].mean().sort_values(ascending=False)
    print(f"\nGL Index by Protocol:")
    for proto, gl in protocol_gl.items():
        print(f"  {proto}: {gl:.3f}")

    print(f"\nOutput saved to {out_dir}")


if __name__ == "__main__":
    main()
