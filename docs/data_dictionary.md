# Data Dictionary

## Overview

This document defines all variables, measurement units, and computation methods used in the datasets and analysis scripts accompanying the paper.

---

## 1. On-Chain Transaction Data (`data/onchain/cross_chain_transactions.csv`)

Monthly aggregated cross-chain transaction statistics per protocol, derived from public blockchain explorers and indexed APIs.

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `protocol` | string | -- | Bridge protocol identifier |
| `month` | string | YYYY-MM | Observation month |
| `daily_transactions` | integer | count | Average daily transactions during month |
| `monthly_transactions` | integer | count | Total transactions in month |
| `avg_transaction_value` | float | USD | Mean transaction value in USD |
| `total_volume_usd` | float | USD | Total transfer volume during month |
| `unique_senders` | integer | count | Unique originating addresses |
| `unique_receivers` | integer | count | Unique destination addresses |
| `median_finality_seconds` | float | seconds | Median time from initiation to finality on destination chain |

---

## 2. Governance Proposals (`data/onchain/governance_proposals.csv`)

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `proposal_id` | string | -- | Unique governance proposal identifier |
| `protocol` | string | -- | Bridge protocol |
| `month` | string | YYYY-MM | Observation month |
| `submission_date` | string | YYYY-MM-DD | Proposal submission date |
| `proposal_type` | string | -- | Category: parameter, upgrade, security, grant, treasury, acquisition, partnership |
| `status` | string | -- | Result: passed, rejected, quorum_not_met |
| `votes_for` | float | tokens | Total voting power in favour |
| `votes_against` | float | tokens | Total voting power against |
| `total_voting_power` | float | tokens | Total voting power eligible |
| `unique_voters` | integer | count | Number of unique addresses that voted |
| `quorum_threshold` | float | tokens | Minimum voting power required for quorum |
| `discussion_period_days` | integer | days | Time window available for discussion before vote |
| `voting_period_days` | integer | days | Duration of voting window |

---

## 3. GitHub Development Metrics (`data/onchain/github_development_metrics.csv`)

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `repo_name` | string | -- | GitHub repository path (owner/repo) |
| `protocol` | string | -- | Associated bridge protocol |
| `month` | string | YYYY-MM | Observation month |
| `total_commits` | integer | count | Number of commits in that month |
| `monthly_active_devs` | integer | count | Developers with at least one commit |
| `contributor_count` | integer | count | Total unique contributors to date |
| `code_quality_score` | float | [0,1] | Composite score: test coverage, linting, review rate |
| `stars` | integer | count | GitHub stars (cumulative) |
| `forks` | integer | count | GitHub forks (cumulative) |
| `open_issues` | integer | count | Open issues at end of month |

---

## 4. Bridge Protocol Panel Data (`data/onchain/bridge_protocol_metrics.csv`)

This is the primary analysis panel: 12 protocols x 24 months = 288 observations.

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `protocol` | string | -- | Protocol identifier |
| `month` | string | YYYY-MM | Observation month |
| `tvl_usd` | float | USD | Total Value Locked at month-end |
| `daily_volume_usd` | float | USD | Average daily volume during month |
| `chains_supported` | integer | count | Number of blockchains connected |
| `monthly_active_addresses` | integer | count | Unique transacting addresses |
| `dev_integrations` | integer | count | Number of third-party applications integrated |
| `gl_index` | float | [0,1] | Composite Governance Legitimacy Index (Equation 6) |
| `pf_i` | float | [0,1] | Procedural Fairness sub-index |
| `rc_i` | float | [0,1] | Resistance to Capture sub-index (Equation 5) |
| `mr_i` | float | [0,1] | Minority Rights Protection sub-index |
| `dq_i` | float | [0,1] | Deliberative Quality sub-index |
| `ol_i` | float | [0,1] | Outcome Legitimacy sub-index |
| `decentralization_index` | float | [0,1] | Composite: token distribution entropy, validator set size, proposal origination diversity |
| `hhi_governance` | float | [0,1] | Herfindahl-Hirschman Index of governance concentration |
| `token_gini` | float | [0,1] | Gini coefficient of token holdings |
| `participation_rate` | float | proportion | Average monthly governance participation |
| `proposal_success_rate` | float | proportion | Fraction of proposals that passed |

### Governance Legitimacy Index (GL_i) -- Equation 6

```
GL_i = 0.25 * PF_i + 0.30 * RC_i + 0.20 * MR_i + 0.15 * DQ_i + 0.10 * OL_i
```

| Component | Weight | Measurement Method |
|-----------|--------|-------------------|
| PF_i (Procedural Fairness) | 0.25 | Structured analysis of proposal deliberation periods, voting transparency, template availability, appeals mechanisms |
| RC_i (Resistance to Capture) | 0.30 | Modified Banzhaf power index accounting for delegation and vote-buying (Equation 5) |
| MR_i (Minority Protection) | 0.20 | Institutional safeguards: quorum thresholds, time-locked execution, supermajority requirements, delegation mechanisms |
| DQ_i (Deliberative Quality) | 0.15 | Transformer-based discourse analysis of argument sophistication, evidence quality, perspective diversity |
| OL_i (Outcome Legitimacy) | 0.10 | Post-implementation assessment: performance vs objectives, value distribution, unintended consequences |

### Resistance to Capture (RC_i) -- Equation 5

```
RC_i = 1 - SUM_w [ (v_w^2 / V^2) * sigmoid(alpha * (p_w - p_bar)) ]
```

Where `v_w` = whale voting power, `V` = total voting weight, `p_w` = proposal alignment with whale interests, `p_bar` = median stakeholder preference.

### Decentralization Index

Composite of three normalized components:
1. Token distribution entropy (Shannon entropy of token holdings distribution)
2. Validator set size (log-normalized count of active validators)
3. Governance proposal origination diversity (fraction of proposals from non-core-team members)

---

## 5. NLP Forum Corpus (`data/nlp/governance_forum_corpus.csv`)

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `post_id` | string | -- | Unique forum post identifier |
| `protocol` | string | -- | Bridge protocol |
| `timestamp` | datetime | UTC ISO-8601 | Post timestamp |
| `author_anonymous_id` | string | -- | Anonymized author identifier |
| `text_cleaned` | string | -- | Post text after preprocessing (lowercased, URLs removed, normalized) |
| `word_count` | integer | count | Token count |
| `topic_label` | string | -- | Dominant topic from LDA model |
| `sentiment_score` | float | [-1,1] | Sentiment polarity from transformer model |
| `argument_sophistication_score` | float | [0,1] | Composite: evidence citation, logical structure, technical depth |
| `perspective_diversity_flag` | binary | 0/1 | Whether post engages with opposing viewpoints |
| `constructive_engagement_flag` | binary | 0/1 | Whether post proposes solutions rather than complaints |

---

## 6. Qualitative Coding Matrix (`data/qualitative/coding_matrix.csv`)

| Variable | Type | Description |
|----------|------|-------------|
| `first_order_code_id` | string | Unique code ID (FOC-001 to FOC-487) |
| `first_order_code_label` | string | Informant-centric label using participant language |
| `second_order_theme_id` | string | Parent theme ID (SOT-01 to SOT-43) |
| `second_order_theme_label` | string | Theoretically grounded theme label |
| `aggregate_dimension` | string | One of: Ecosystem Value Creation, Governance Legitimacy, Coordination Mechanisms, Temporal Dynamics, Competitive Positioning |
| `interview_count` | integer | Number of interviews where code appeared |
| `frequency` | integer | Total mentions across all interviews |
| `representative_quote_anonymized` | string | Illustrative quote with role descriptor only |

---

## 7. Financial Data (`data/financial/`)

### `aggregated_revenue_metrics.csv`

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `protocol` | string | -- | Protocol identifier |
| `month` | string | YYYY-MM | Observation month |
| `monthly_revenue_usd` | float | USD | Monthly protocol revenue |
| `infrastructure_cost_usd` | float | USD | Infrastructure operating cost |
| `security_cost_usd` | float | USD | Security audit and monitoring cost |
| `development_cost_usd` | float | USD | Core development cost |
| `total_cost_usd` | float | USD | Total operating expenditure |
| `net_margin` | float | proportion | Operating income / revenue |

### `unit_economics_normalized.csv`

| Variable | Type | Unit | Description |
|----------|------|------|-------------|
| `protocol` | string | -- | Protocol identifier |
| `month` | string | YYYY-MM | Observation month |
| `cost_per_transaction` | float | USD | Marginal cost per transaction |
| `revenue_per_active_user` | float | USD | Revenue per active user |
| `customer_acquisition_cost` | float | USD | Customer acquisition cost |
| `lifetime_value` | float | USD | Estimated user lifetime value |
| `ltv_cac_ratio` | float | ratio | Lifetime value / acquisition cost |

---

## 9. Central Protocol Parameters (`data/protocol_parameters.json`)

All protocol-specific anchors and configuration values used by the data assembly scripts are centralized in this JSON file. Modifying parameters here propagates to all generated datasets without editing source code.

| Key | Scope | Description |
|-----|-------|-------------|
| `protocols` | Global | Ordered list of 12 protocol identifiers |
| `gl_anchors` | Per-protocol | Governance Legitimacy dimension anchors (PF, RC, MR, DQ, OL, GL) |
| `tvl_endpoint` | Per-protocol | Target TVL at observation end (USD) |
| `tvl_start` | Per-protocol | TVL at observation start (USD) |
| `chains_supported` | Per-protocol | Number of blockchain networks supported |
| `daily_volume_ratio` | Per-protocol | Daily volume as fraction of TVL |
| `dev_integrations` | Per-protocol | Developer integration count at endpoint |
| `monthly_active_addresses_endpoint` | Per-protocol | MAA at observation end |
| `protocol_age_start_months` | Per-protocol | Protocol age in months at observation start |
| `token_distribution_plan` | Per-protocol | Pre-launch token distribution ratio |
| `btc_monthly_returns` | Per-month | BTC monthly returns (Jan 2023 -- Dec 2024) |
| `token_gini_base` | Per-protocol | Baseline token distribution Gini coefficient |
| `participation_rate_base` | Per-protocol | Baseline governance participation rate |
| `proposal_success_rate_base` | Per-protocol | Baseline proposal success rate |
| `token_base_price` | Per-protocol | Reference token price (USD) |
| `governance_proposal_profiles` | Per-protocol | Monthly proposal rate and type distribution |
| `governance_status_weights` | Global | Proposal outcome probabilities (passed/rejected/quorum_not_met) |
| `revenue_profiles` | Per-protocol | Base revenue, growth rate, cost ratio |
| `forum_activity_rates` | Per-protocol | Monthly forum post rate |
| `github_dev_profiles` | Per-protocol | Commits, PRs, issues closed, contributors |
| `transaction_profiles` | Per-protocol | Daily transactions, average transaction value |

