import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR


def load_governance_data(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    required = ["proposal_id", "protocol", "month", "proposal_type",
                 "status", "votes_for", "votes_against"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def compute_proposal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df["total_votes"] = df["votes_for"] + df["votes_against"]
    df["approval_rate"] = np.where(
        df["total_votes"] > 0,
        df["votes_for"] / df["total_votes"],
        0.0,
    )
    df["passed"] = (df["status"] == "passed").astype(int)

    monthly = df.groupby(["protocol", "month"]).agg(
        proposal_count=("proposal_id", "count"),
        avg_approval_rate=("approval_rate", "mean"),
        avg_unique_voters=("unique_voters", "mean"),
        success_rate=("passed", "mean"),
    ).reset_index()
    return monthly


def compute_power_concentration(df: pd.DataFrame) -> pd.DataFrame:
    df["total_votes"] = df["votes_for"] + df["votes_against"]
    df["approval_rate"] = np.where(
        df["total_votes"] > 0,
        df["votes_for"] / df["total_votes"],
        0.0,
    )

    hhi = df.groupby(["protocol", "month"]).agg(
        max_approval=("approval_rate", "max"),
        quorum_not_met_count=("status", lambda x: (x == "quorum_not_met").sum()),
    ).reset_index()
    return hhi


def categorize_proposals(df: pd.DataFrame) -> pd.DataFrame:
    category_map = {
        "parameter": "technical",
        "upgrade": "technical",
        "treasury": "financial",
        "operational": "operational",
    }
    df["category_group"] = df["proposal_type"].map(category_map).fillna("other")
    return df


def main():
    gov_file = ONCHAIN_DIR / "governance_proposals.csv"
    if not gov_file.exists():
        print(f"Governance file not found: {gov_file}")
        return

    df = load_governance_data(gov_file)
    if df.empty:
        print("No governance data found.")
        return

    df = categorize_proposals(df)
    monthly = compute_proposal_metrics(df)
    concentration = compute_power_concentration(df)

    out_dir = OUTPUT_DIR / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    monthly.to_csv(out_dir / "monthly_governance_metrics.csv", index=False)
    concentration.to_csv(out_dir / "power_concentration.csv", index=False)

    print(f"Summary:")
    print(f"  Total proposals: {len(df):,}")
    print(f"  Protocols: {df['protocol'].nunique()}")
    print(f"  Status distribution: {df['status'].value_counts().to_dict()}")
    print(f"Output saved to {out_dir}")


if __name__ == "__main__":
    main()
