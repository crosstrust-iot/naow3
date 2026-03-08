import sys
import os
import time
import json
import csv
import requests
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ONCHAIN_DIR

GITHUB_API = "https://api.github.com"
TOKEN = os.environ.get("GITHUB_TOKEN", "")

HEADERS = {"Accept": "application/vnd.github.v3+json"}
if TOKEN:
    HEADERS["Authorization"] = f"token {TOKEN}"

PROTOCOL_REPOS = {
    "layerzero": ["LayerZero-Labs/LayerZero", "LayerZero-Labs/LayerZero-v2"],
    "wormhole": ["wormhole-foundation/wormhole"],
    "axelar": ["axelarnetwork/axelar-core", "axelarnetwork/axelar-cgp-solidity"],
    "synapse": ["synapsecns/sanguine"],
    "stargate": ["stargate-protocol/stargate-v2"],
    "multichain": ["anyswap/CrossChain-Bridge"],
    "celer": ["celer-network/cBridge-cowa"],
    "ccip": ["smartcontractkit/ccip"],
    "ibc": ["cosmos/ibc-go"],
    "lifi": ["lifinance/sdk"],
    "socket": ["SocketDotTech/socket-DL"],
    "across": ["across-protocol/contracts"],
}


def fetch_repo_info(owner: str, repo: str) -> dict:
    url = f"{GITHUB_API}/repos/{owner}/{repo}"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_commit_count(owner: str, repo: str, since: str, until: str) -> int:
    url = f"{GITHUB_API}/repos/{owner}/{repo}/commits"
    params = {"since": since, "until": until, "per_page": 1}
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()

    if "Link" in resp.headers:
        links = resp.headers["Link"]
        for part in links.split(","):
            if 'rel="last"' in part:
                page_url = part.split(";")[0].strip().strip("<>")
                page_num = int(page_url.split("page=")[-1])
                return page_num
    return len(resp.json())


def fetch_contributors(owner: str, repo: str) -> list[dict]:
    url = f"{GITHUB_API}/repos/{owner}/{repo}/contributors"
    params = {"per_page": 100}
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_monthly_commits(owner: str, repo: str, year: int, month: int) -> int:
    since = f"{year}-{month:02d}-01T00:00:00Z"
    if month == 12:
        until = f"{year + 1}-01-01T00:00:00Z"
    else:
        until = f"{year}-{month + 1:02d}-01T00:00:00Z"
    return fetch_commit_count(owner, repo, since, until)


def main():
    output_file = ONCHAIN_DIR / "github_development_metrics.csv"
    ONCHAIN_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "repo_name", "protocol", "month", "total_commits",
            "monthly_active_devs", "contributor_count", "code_quality_score",
            "stars", "forks", "open_issues",
        ])

        for protocol, repos in PROTOCOL_REPOS.items():
            for repo_path in repos:
                owner, repo = repo_path.split("/")
                print(f"Processing {repo_path}...")

                try:
                    info = fetch_repo_info(owner, repo)
                    stars = info.get("stargazers_count", 0)
                    forks = info.get("forks_count", 0)
                    open_issues = info.get("open_issues_count", 0)
                except requests.exceptions.HTTPError as e:
                    print(f"  Failed to fetch repo info: {e}")
                    continue

                try:
                    contributors = fetch_contributors(owner, repo)
                    contributor_count = len(contributors)
                except requests.exceptions.HTTPError:
                    contributor_count = 0

                for year in [2023, 2024]:
                    for month in range(1, 13):
                        try:
                            commits = fetch_monthly_commits(owner, repo, year, month)
                        except requests.exceptions.HTTPError:
                            commits = 0

                        month_str = f"{year}-{month:02d}"
                        writer.writerow([
                            repo_path, protocol, month_str, commits,
                            "", contributor_count, "",
                            stars, forks, open_issues,
                        ])
                        time.sleep(0.5)

                print(f"  Done: {contributor_count} contributors, {stars} stars")
                time.sleep(1)

    print(f"\nOutput: {output_file}")


if __name__ == "__main__":
    main()
