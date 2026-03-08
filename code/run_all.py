import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from config import OUTPUT_DIR, ONCHAIN_DIR, DATA_DIR

REQUIRED_DATA = [
    ONCHAIN_DIR / "bridge_protocol_metrics.csv",
    ONCHAIN_DIR / "governance_proposals.csv",
    ONCHAIN_DIR / "cross_chain_transactions.csv",
    DATA_DIR / "nlp" / "governance_forum_corpus.csv",
]

STEPS = [
    ("01: Governance processing",   "02_data_processing.governance_data_processing"),
    ("01: Transaction processing",  "02_data_processing.transaction_processing"),
    ("02: Sentiment analysis",      "03_nlp_analysis.sentiment_analysis"),
    ("02: Topic modeling",          "03_nlp_analysis.topic_modeling"),
    ("03: GL index computation",    "04_statistical_analysis.governance_legitimacy_index"),
    ("03: Panel data regression",   "04_statistical_analysis.panel_data_regression"),
    ("03: Inverted U-shape test",   "04_statistical_analysis.inverted_u_shape_test"),
    ("04: Value creation model",    "05_econometric_models.value_creation_model"),
    ("04: Token valuation model",   "05_econometric_models.token_valuation_model"),
    ("04: Ecosystem orchestration", "05_econometric_models.ecosystem_orchestration_model"),
    ("05: TVL evolution plot",      "06_visualization.tvl_evolution_plot"),
    ("05: Innovation diffusion",    "06_visualization.innovation_diffusion_plot"),
]

SLOW_STEPS = [
    ("03: Monte Carlo simulation",  "04_statistical_analysis.monte_carlo_simulation"),
]


def check_data() -> bool:
    missing = [f for f in REQUIRED_DATA if not f.exists()]
    if missing:
        print("ERROR: Required data files not found:")
        for f in missing:
            print(f"  - {f.relative_to(DATA_DIR.parent)}")
        print("\nPlease place the dataset files in the data/ directory.")
        print("Contact the corresponding author to obtain the dataset.")
        return False
    return True


def run_step(label: str, module_path: str) -> bool:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    try:
        import importlib
        mod = importlib.import_module(module_path)
        importlib.reload(mod)
        mod.main()
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    if not check_data():
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    results = {}

    skip_slow = "--skip-mc" in sys.argv

    for label, module_path in STEPS:
        ok = run_step(label, module_path)
        results[label] = ok

    if not skip_slow:
        for label, module_path in SLOW_STEPS:
            ok = run_step(label, module_path)
            results[label] = ok

    elapsed = time.time() - start

    print(f"\n{'='*70}")
    print(f"  PIPELINE SUMMARY")
    print(f"{'='*70}")
    for label, ok in results.items():
        status = "OK" if ok else "FAILED"
        print(f"  [{status}] {label}")

    failed = sum(1 for v in results.values() if not v)
    print(f"\n  Total: {len(results)} steps, {len(results) - failed} passed, {failed} failed")
    print(f"  Elapsed: {elapsed:.1f}s")

    if skip_slow:
        print("\n  Note: Monte Carlo skipped (run without --skip-mc to include)")


if __name__ == "__main__":
    main()
