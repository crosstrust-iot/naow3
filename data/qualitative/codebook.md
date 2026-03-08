# Codebook for Qualitative Analysis

## Overview

This codebook documents the systematic coding process following the Gioia methodology for rigorous inductive theory building. The qualitative analysis was conducted on 62 semi-structured interviews across six stakeholder categories.

## Interview Participants

| Category | Count | Avg Duration (min) |
|----------|-------|---------------------|
| Bridge protocol developers | 18 | 54 |
| Institutional liquidity providers | 14 | 48 |
| Integrated DeFi protocols | 12 | 51 |
| Validator operators | 8 | 55 |
| Venture capital investors | 6 | 47 |
| Regulatory compliance officers | 4 | 58 |

## Coding Process

### Stage 1: First-Order Coding
- Generated 487 codes using informant-centric language
- Codes captured raw concepts, actions, and perceptions expressed by participants
- Two independent coders achieved inter-rater reliability (Cohen's kappa = 0.82)

### Stage 2: Second-Order Themes
- Consolidated first-order codes into 43 theoretical themes
- Themes grouped by conceptual similarity and theoretical relevance
- Iterative refinement through constant comparison

### Stage 3: Aggregate Dimensions
- Five core constructs emerged from second-order themes:
  1. **Ecosystem Value Creation** - Mechanisms through which bridges generate and distribute value
  2. **Governance Legitimacy** - Perceived appropriateness of decision-making processes
  3. **Coordination Mechanisms** - How stakeholders align behavior without hierarchy
  4. **Temporal Dynamics** - Evolution of decentralization over protocol lifecycle
  5. **Competitive Positioning** - Strategic differentiation in permissionless markets

## Coding Matrix Schema

The `coding_matrix.csv` file maps each first-order code to its parent theme and aggregate dimension:

| Column | Description |
|--------|-------------|
| `first_order_code_id` | Unique identifier (FOC-001 through FOC-487) |
| `first_order_code_label` | Informant-centric label |
| `second_order_theme_id` | Parent theme (SOT-01 through SOT-43) |
| `second_order_theme_label` | Theoretically grounded theme label |
| `aggregate_dimension` | One of the five core constructs |
| `interview_count` | Number of interviews where this code appeared |
| `frequency` | Total mentions across all interviews |
| `representative_quote_anonymized` | Illustrative quote with role descriptor only |

## Anonymization Protocol

- All participant names replaced with role descriptors
- Organization names replaced with protocol type descriptors
- Geographic locations removed
- Temporal references generalized where identifying
- Financial figures rounded to prevent identification
