import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR, OBSERVATION_START, OBSERVATION_END


def load_transactions(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    required = ["protocol", "month", "daily_transactions", "total_volume_usd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    initial = len(df)
    df = df.dropna(subset=["protocol", "month", "total_volume_usd"])
    mask = (df["month"] >= OBSERVATION_START) & (df["month"] <= OBSERVATION_END)
    df = df[mask]
    print(f"Rows: {initial} -> {len(df)} after cleaning")
    return df


def compute_monthly_protocol_metrics(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["protocol", "month"]).agg(
        daily_transactions=("daily_transactions", "mean"),
        monthly_transactions=("monthly_transactions", "sum"),
        total_volume_usd=("total_volume_usd", "sum"),
        avg_transaction_value=("avg_transaction_value", "mean"),
        unique_senders=("unique_senders", "sum"),
        unique_receivers=("unique_receivers", "sum"),
    ).reset_index()
    return grouped


def main():
    tx_file = ONCHAIN_DIR / "cross_chain_transactions.csv"
    if not tx_file.exists():
        print(f"Transaction file not found: {tx_file}")
        return

    df = load_transactions(tx_file)
    if df.empty:
        print("No transaction data found.")
        return

    df = clean_transactions(df)
    monthly = compute_monthly_protocol_metrics(df)

    out_dir = OUTPUT_DIR / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    monthly.to_csv(out_dir / "monthly_protocol_metrics.csv", index=False)

    print(f"Summary Statistics:")
    print(f"  Total records: {len(df):,}")
    print(f"  Total volume: ${df['total_volume_usd'].sum():,.0f}")
    print(f"  Protocols: {df['protocol'].nunique()}")
    print(f"  Observation period: {df['month'].min()} to {df['month'].max()}")
    print(f"Output saved to {out_dir}")


if __name__ == "__main__":
    main()
