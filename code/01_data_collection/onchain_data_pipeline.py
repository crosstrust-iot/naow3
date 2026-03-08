import sys
import os
import time
import json
import requests
from pathlib import Path
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR, PROTOCOLS, OBSERVATION_START, OBSERVATION_END

DEFILLAMA_BASE = "https://api.llama.fi"
DEFILLAMA_BRIDGES = "https://bridges.llama.fi"


def fetch_bridge_tvl_history(bridge_id: str) -> list[dict]:
    url = f"{DEFILLAMA_BASE}/protocol/{bridge_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    tvl_history = []
    for entry in data.get("tvl", []):
        ts = datetime.fromtimestamp(entry["date"], tz=timezone.utc)
        tvl_history.append({
            "date": ts.strftime("%Y-%m-%d"),
            "tvl_usd": entry["totalLiquidityUSD"],
        })
    return tvl_history


def fetch_bridge_volumes(bridge_id: int) -> list[dict]:
    url = f"{DEFILLAMA_BRIDGES}/bridgevolume/{bridge_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    volumes = []
    for entry in data:
        ts = datetime.fromtimestamp(entry["date"], tz=timezone.utc)
        volumes.append({
            "date": ts.strftime("%Y-%m-%d"),
            "deposit_usd": float(entry.get("depositUSD", 0)),
            "withdraw_usd": float(entry.get("withdrawUSD", 0)),
        })
    return volumes


def fetch_all_bridges() -> list[dict]:
    url = f"{DEFILLAMA_BRIDGES}/bridges"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json().get("bridges", [])


PROTOCOL_DEFILLAMA_SLUGS = {
    "layerzero": "stargate",
    "wormhole": "wormhole",
    "axelar": "axelar",
    "synapse": "synapse",
    "multichain": "multichain",
    "celer": "celer-cbridge",
    "ccip": "chainlink-ccip",
    "across": "across",
}


def main():
    output_dir = ONCHAIN_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Fetching bridge list from DefiLlama...")
    bridges = fetch_all_bridges()
    bridge_map = {b["name"].lower(): b for b in bridges}

    print(f"Found {len(bridges)} bridges in DefiLlama")

    for protocol, slug in PROTOCOL_DEFILLAMA_SLUGS.items():
        print(f"\nProcessing {protocol} (slug: {slug})")

        try:
            tvl_data = fetch_bridge_tvl_history(slug)
            if tvl_data:
                output_file = output_dir / f"{protocol}_tvl_history.json"
                with open(output_file, "w") as f:
                    json.dump(tvl_data, f, indent=2)
                print(f"  TVL history: {len(tvl_data)} data points saved")
        except requests.exceptions.HTTPError as e:
            print(f"  TVL fetch failed: {e}")

        matched = None
        for b in bridges:
            if slug.lower() in b.get("name", "").lower() or slug.lower() in b.get("displayName", "").lower():
                matched = b
                break

        if matched:
            bridge_id = matched["id"]
            try:
                volumes = fetch_bridge_volumes(bridge_id)
                if volumes:
                    output_file = output_dir / f"{protocol}_volumes.json"
                    with open(output_file, "w") as f:
                        json.dump(volumes, f, indent=2)
                    print(f"  Volume history: {len(volumes)} data points saved")
            except requests.exceptions.HTTPError as e:
                print(f"  Volume fetch failed: {e}")
        else:
            print(f"  Bridge not found in DefiLlama bridge list")

        time.sleep(1)

    print("\nData collection complete.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
