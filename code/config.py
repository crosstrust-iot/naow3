import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

ONCHAIN_DIR = DATA_DIR / "onchain"
NLP_DIR = DATA_DIR / "nlp"
QUALITATIVE_DIR = DATA_DIR / "qualitative"
FINANCIAL_DIR = DATA_DIR / "financial"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROTOCOLS = [
    "layerzero", "wormhole", "axelar", "synapse", "stargate",
    "multichain", "celer", "ccip", "ibc", "lifi", "socket", "across",
]

OBSERVATION_START = "2023-01"
OBSERVATION_END = "2024-12"

GL_WEIGHTS = {
    "pf": 0.25,
    "rc": 0.30,
    "mr": 0.20,
    "dq": 0.15,
    "ol": 0.10,
}

RANDOM_SEED = 42
MONTE_CARLO_ITERATIONS = 10000
BOOTSTRAP_ITERATIONS = 1000
SIGNIFICANCE_LEVEL = 0.05
