import sys
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, OUTPUT_DIR


def load_panel(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["month"] + "-01")
    return df


def plot_tvl_evolution(df: pd.DataFrame, output_path: Path):
    fig, ax = plt.subplots(figsize=(14, 8))

    protocol_colors = {
        "layerzero": "#4292C6",
        "wormhole": "#E06666",
        "axelar": "#6AA84F",
        "synapse": "#8E7CC3",
        "multichain": "#E69138",
        "celer": "#76A5AF",
        "ccip": "#C27BA0",
        "ibc": "#93C47D",
        "stargate": "#F6B26B",
        "across": "#3D85C6",
        "lifi": "#A64D79",
        "socket": "#B6D7A8",
    }

    protocol_markers = {
        "layerzero": "s",
        "wormhole": "^",
        "axelar": "o",
        "synapse": "p",
        "multichain": "D",
        "celer": "v",
        "ccip": "*",
        "ibc": "h",
        "stargate": "X",
        "across": "P",
        "lifi": "d",
        "socket": ">",
    }

    for protocol in df["protocol"].unique():
        pdata = df[df["protocol"] == protocol].sort_values("date")
        color = protocol_colors.get(protocol, "#666666")
        marker = protocol_markers.get(protocol, "o")

        style = "--" if protocol == "multichain" else "-"

        ax.plot(pdata["date"], pdata["tvl_usd"] / 1e6,
                color=color, marker=marker, markersize=4,
                linewidth=2, linestyle=style, label=protocol.capitalize())

    if "multichain" in df["protocol"].values:
        mc_data = df[df["protocol"] == "multichain"]
        collapse_date = mc_data[mc_data["tvl_usd"] == 0]["date"].min()
        if pd.notna(collapse_date):
            ax.axvline(x=collapse_date, color="red", linestyle="--", alpha=0.5, linewidth=1.5)
            ax.annotate("Multichain Failure", xy=(collapse_date, ax.get_ylim()[1] * 0.95),
                        fontsize=9, color="red", ha="center")

    ax.set_xlabel("Time Period", fontsize=12)
    ax.set_ylabel("Total Value Locked ($M)", fontsize=12)
    ax.set_title("Evolution of TVL Across Bridge Protocols", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b'%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45, ha="right")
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

    plot_tvl_evolution(df, out_dir / "tvl_evolution.png")
    print(f"Figures saved to {out_dir}")


if __name__ == "__main__":
    main()
