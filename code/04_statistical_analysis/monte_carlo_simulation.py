import sys
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ONCHAIN_DIR, OUTPUT_DIR, GL_WEIGHTS,
    MONTE_CARLO_ITERATIONS, BOOTSTRAP_ITERATIONS, RANDOM_SEED,
)

EXOG_COLS = ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i", "log_chains"]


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
    df["log_chains"] = np.log1p(df["chains_supported"])
    return df


def within_transform(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        entity_mean = out.groupby("protocol")[col].transform("mean")
        time_mean = out.groupby("month")[col].transform("mean")
        grand_mean = out[col].mean()
        out[col] = out[col] - entity_mean - time_mean + grand_mean
    return out


def run_base_regression(df: pd.DataFrame) -> dict:
    panel = df.copy()
    panel["protocol_id"] = pd.Categorical(panel["protocol"]).codes
    panel["time_id"] = pd.Categorical(panel["month"]).codes
    panel = panel.set_index(["protocol_id", "time_id"])

    dep = panel["log_tvl"]
    exog = sm.add_constant(panel[EXOG_COLS])

    model = PanelOLS(dep, exog, entity_effects=True, time_effects=True, drop_absorbed=True)
    result = model.fit(cov_type="clustered", cluster_entity=True)
    return {
        "params": result.params.to_dict(),
        "r2": result.rsquared,
    }


def run_fast_regression(df: pd.DataFrame) -> dict:
    all_cols = EXOG_COLS + ["log_tvl"]
    wt = within_transform(df, all_cols)
    y = wt["log_tvl"].values
    X = sm.add_constant(wt[EXOG_COLS].values)
    try:
        result = sm.OLS(y, X).fit()
        params = dict(zip(["const"] + EXOG_COLS, result.params))
        return {"params": params, "r2": result.rsquared}
    except Exception:
        return {}


def monte_carlo_measurement_error(df: pd.DataFrame, n_iter: int, error_pct: float, rng: np.random.Generator) -> dict:
    base = run_base_regression(df)
    base_params = base["params"]

    param_distributions = {k: [] for k in base_params}

    for i in range(n_iter):
        df_noisy = df.copy()
        for col in ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i"]:
            noise = rng.normal(0, df_noisy[col].std() * error_pct, size=len(df_noisy))
            df_noisy[col] = np.clip(df_noisy[col] + noise, 0, 1)

        df_noisy["gl_index"] = (
            GL_WEIGHTS["pf"] * df_noisy["pf_i"]
            + GL_WEIGHTS["rc"] * df_noisy["rc_i"]
            + GL_WEIGHTS["mr"] * df_noisy["mr_i"]
            + GL_WEIGHTS["dq"] * df_noisy["dq_i"]
            + GL_WEIGHTS["ol"] * df_noisy["ol_i"]
        )

        try:
            result = run_fast_regression(df_noisy)
            if not result:
                continue
            for k, v in result["params"].items():
                if k in param_distributions:
                    param_distributions[k].append(v)
        except Exception:
            continue

    summary = {}
    for param, values in param_distributions.items():
        if not values:
            continue
        arr = np.array(values)
        ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
        base_val = base_params.get(param, np.nan)
        summary[param] = {
            "mean": np.mean(arr),
            "std": np.std(arr),
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "base_value": base_val,
            "base_within_ci": bool(ci_lo <= base_val <= ci_hi),
        }
    return summary


def monte_carlo_omitted_variable(df: pd.DataFrame, n_iter: int, bias_corr: float, rng: np.random.Generator) -> dict:
    base = run_base_regression(df)
    base_params = base["params"]

    param_distributions = {k: [] for k in base_params}

    for i in range(n_iter):
        df_biased = df.copy()
        omitted = rng.normal(0, 1, size=len(df_biased))
        for col in ["pf_i", "rc_i", "mr_i", "dq_i", "ol_i"]:
            df_biased[col] = df_biased[col] + bias_corr * omitted * df_biased[col].std()
            df_biased[col] = np.clip(df_biased[col], 0, 1)

        try:
            result = run_fast_regression(df_biased)
            if not result:
                continue
            for k, v in result["params"].items():
                if k in param_distributions:
                    param_distributions[k].append(v)
        except Exception:
            continue

    summary = {}
    for param, values in param_distributions.items():
        if not values:
            continue
        arr = np.array(values)
        summary[param] = {
            "mean": np.mean(arr),
            "std": np.std(arr),
            "ci_lower": np.percentile(arr, 2.5),
            "ci_upper": np.percentile(arr, 97.5),
            "base_value": base_params.get(param, np.nan),
        }
    return summary


def bootstrap_resampling(df: pd.DataFrame, n_iter: int, rng: np.random.Generator) -> dict:
    base = run_base_regression(df)
    base_params = base["params"]
    protocols = df["protocol"].unique()

    param_distributions = {k: [] for k in base_params}

    for i in range(n_iter):
        sampled_protocols = rng.choice(protocols, size=len(protocols), replace=True)
        frames = []
        for p in sampled_protocols:
            frames.append(df[df["protocol"] == p].copy())
        df_boot = pd.concat(frames, ignore_index=True)

        try:
            result = run_fast_regression(df_boot)
            if not result:
                continue
            for k, v in result["params"].items():
                if k in param_distributions:
                    param_distributions[k].append(v)
        except Exception:
            continue

    summary = {}
    for param, values in param_distributions.items():
        if not values:
            continue
        arr = np.array(values)
        summary[param] = {
            "mean": np.mean(arr),
            "std": np.std(arr),
            "ci_lower": np.percentile(arr, 2.5),
            "ci_upper": np.percentile(arr, 97.5),
            "base_value": base_params.get(param, np.nan),
        }
    return summary


def leave_one_out(df: pd.DataFrame) -> dict:
    base = run_base_regression(df)
    base_params = base["params"]
    protocols = df["protocol"].unique()

    deviations = {k: [] for k in base_params}

    for p in protocols:
        df_loo = df[df["protocol"] != p].copy()
        try:
            result = run_base_regression(df_loo)
            for k, v in result["params"].items():
                if base_params.get(k, 0) != 0:
                    dev = abs(v - base_params[k]) / abs(base_params[k]) * 100
                    deviations[k].append({"excluded": p, "deviation_pct": dev, "value": v})
        except Exception:
            continue

    summary = {}
    for param, devs in deviations.items():
        if devs:
            max_dev = max(devs, key=lambda x: x["deviation_pct"])
            summary[param] = {
                "max_deviation_pct": max_dev["deviation_pct"],
                "max_deviation_protocol": max_dev["excluded"],
                "mean_deviation_pct": np.mean([d["deviation_pct"] for d in devs]),
            }
    return summary


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    panel_file = ONCHAIN_DIR / "bridge_protocol_metrics.csv"
    if not panel_file.exists():
        print(f"File not found: {panel_file}")
        return

    df = load_panel(panel_file)
    if df.empty:
        print("Empty panel data. Please populate with actual data.")
        return

    print(f"Loaded {len(df)} observations")
    print(f"Running {MONTE_CARLO_ITERATIONS} Monte Carlo iterations...\n")

    print("1. Monte Carlo: 50% measurement error")
    mc_error = monte_carlo_measurement_error(df, MONTE_CARLO_ITERATIONS, 0.50, rng)
    for param, stats_dict in mc_error.items():
        print(f"  {param}: base={stats_dict['base_value']:.4f}, "
              f"MC mean={stats_dict['mean']:.4f}, "
              f"95% CI=[{stats_dict['ci_lower']:.4f}, {stats_dict['ci_upper']:.4f}]")

    print("\n2. Monte Carlo: Omitted variable bias (r=0.3)")
    mc_omit = monte_carlo_omitted_variable(df, MONTE_CARLO_ITERATIONS, 0.30, rng)
    for param, stats_dict in mc_omit.items():
        print(f"  {param}: base={stats_dict['base_value']:.4f}, "
              f"MC mean={stats_dict['mean']:.4f}, "
              f"95% CI=[{stats_dict['ci_lower']:.4f}, {stats_dict['ci_upper']:.4f}]")

    print(f"\n3. Bootstrap resampling ({BOOTSTRAP_ITERATIONS} iterations)")
    bootstrap = bootstrap_resampling(df, BOOTSTRAP_ITERATIONS, rng)
    for param, stats_dict in bootstrap.items():
        print(f"  {param}: base={stats_dict['base_value']:.4f}, "
              f"boot mean={stats_dict['mean']:.4f}, "
              f"95% CI=[{stats_dict['ci_lower']:.4f}, {stats_dict['ci_upper']:.4f}]")

    print("\n4. Leave-one-protocol-out cross-validation")
    loo = leave_one_out(df)
    for param, stats_dict in loo.items():
        print(f"  {param}: max deviation={stats_dict['max_deviation_pct']:.1f}% "
              f"(excluding {stats_dict['max_deviation_protocol']}), "
              f"mean deviation={stats_dict['mean_deviation_pct']:.1f}%")

    out_dir = OUTPUT_DIR / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "measurement_error": mc_error,
        "omitted_variable": mc_omit,
        "bootstrap": bootstrap,
        "leave_one_out": loo,
    }

    for name, data in results.items():
        pd.DataFrame(data).T.to_csv(out_dir / f"{name}_results.csv")

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
