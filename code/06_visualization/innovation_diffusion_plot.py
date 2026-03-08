import sys
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR


def load_panel(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["month"] + "-01")
    return df


def classify_bridge_type(protocol: str) -> str:
    types = {
        "layerzero": "Third-Party Bridges",
        "wormhole": "Third-Party Bridges",
        "axelar": "Third-Party Bridges",
        "synapse": "Third-Party Bridges",
        "stargate": "Third-Party Bridges",
        "multichain": "Third-Party Bridges",
        "celer": "Third-Party Bridges",
        "across": "Third-Party Bridges",
        "ibc": "Native Protocols",
        "ccip": "Oracle-Based",
        "lifi": "Aggregators",
        "socket": "Aggregators",
    }
    return types.get(protocol, "Other")


def plot_innovation_diffusion(df: pd.DataFrame, output_path: Path):
    df = df.copy()
    df["bridge_type"] = df["protocol"].apply(classify_bridge_type)

    monthly_type = df.groupby(["date", "bridge_type"]).agg(
        total_volume=("daily_volume_usd", "sum"),
        total_tvl=("tvl_usd", "sum"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(14, 8))

    type_colors = {
        "Third-Party Bridges": "#4292C6",
        "Native Protocols": "#E69138",
        "Oracle-Based": "#6AA84F",
        "Aggregators": "#8E7CC3",
    }

    type_styles = {
        "Third-Party Bridges": "-",
        "Native Protocols": "--",
        "Oracle-Based": ":",
        "Aggregators": "-.",
    }

    for btype in ["Third-Party Bridges", "Native Protocols", "Oracle-Based", "Aggregators"]:
        tdata = monthly_type[monthly_type["bridge_type"] == btype].sort_values("date")
        if tdata.empty:
            continue
        ax.plot(tdata["date"], tdata["total_tvl"] / 1e6,
                color=type_colors.get(btype, "#666"),
                linestyle=type_styles.get(btype, "-"),
                linewidth=2.5, label=btype)

    quarter_boundaries = pd.date_range("2023-01-01", "2025-01-01", freq="QS")
    for i, qdate in enumerate(quarter_boundaries):
        if qdate >= df["date"].min() and qdate <= df["date"].max():
            ax.axvline(x=qdate, color="gray", alpha=0.1, linewidth=0.5)

    phase_boundaries = [
        ("2023-10-01", "Standardization"),
        ("2024-07-01", "Consolidation"),
    ]
    for date_str, label in phase_boundaries:
        pdate = pd.to_datetime(date_str)
        if pdate >= df["date"].min() and pdate <= df["date"].max():
            ax.axvline(x=pdate, color="gray", alpha=0.4, linewidth=1.5)
            ax.text(pdate, ax.get_ylim()[1] * 0.95, label,
                    rotation=90, va="top", ha="right", fontsize=9, color="gray")

    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Total Value Locked ($M)", fontsize=12)
    ax.set_title("Innovation Diffusion Waves in Cross-Chain Infrastructure", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel(panel_file)
    if df.empty:
        print("Empty panel data.")
        return

    out_dir = OUTPUT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_innovation_diffusion(df, out_dir / "innovation_diffusion.png")
    print(f"Figures saved to {out_dir}")


if __name__ == "__main__":
    main()
