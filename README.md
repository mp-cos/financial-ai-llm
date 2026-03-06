# financial-ai-llm

**LLMs Applied to Financial Reasoning: Benchmarks, Experiments, and RL Agent Design**

## Abstract

This repository investigates the application of large language models to financial reasoning tasks, with a specific focus on distressed credit analysis and restructuring negotiation. We evaluate LLM performance on established financial benchmarks, demonstrate LLM-assisted extraction of structured data from SEC filings and credit agreements, and build an LLM-based agent that plays a Chapter 11 restructuring negotiation environment. The results inform the design of RL post-training pipelines for financial reasoning agents — connecting LLM intelligence to the `distressed-credit-env` RL environment.

## Why Finance?

Financial reasoning is one of the most compelling benchmark domains for LLMs because it demands capabilities that stress-test language models across multiple dimensions simultaneously. A single financial question — "What is the implied recovery rate for unsecured creditors under the proposed plan of reorganization?" — requires numerical extraction from long documents, multi-step arithmetic, domain-specific terminology, temporal reasoning (which fiscal period?), and judgment under uncertainty. These challenges exist in other domains, but finance uniquely combines all of them in every question, with the added pressure that errors have direct economic consequences.

The restructuring subdomain is particularly interesting because it adds **strategic reasoning** on top of financial analysis. A restructuring negotiation is not just about computing the right number — it's about choosing the right action (accept, reject, counter-propose, object) at the right time, against adversaries with different information and incentives. This multi-round, multi-stakeholder dynamic makes restructuring a natural fit for RL-based agent training, where the LLM provides financial knowledge and the RL training loop teaches strategic behavior.

## Notebooks

| # | Notebook | Description |
|---|---|---|
| 01 | `financebench_evaluation` | Evaluate gpt-4.1-mini on 20 FinanceBench questions with zero-shot and chain-of-thought prompts. Analyze accuracy by question type and derive implications for RL observation space design. |
| 02 | `sec_filing_parsing` | LLM-assisted extraction of risk factors and financial metrics from SEC 10-K filings. Case study: Chesapeake Energy (2019), which filed Chapter 11 in June 2020. Distress probability assessment and scaling analysis. |
| 03 | `credit_agreement_analysis` | Automated extraction and analysis of credit agreement provisions (covenants, restricted payments, cross-default). 8-quarter covenant headroom projection with breach detection and scenario analysis. |
| 04 | `rl_agent_llm_bridge` | LLM zero-shot agent playing distressed-credit-env. Behavioral analysis, comparison to random baseline, projected RL post-training learning curves, and GRPO training loop architecture. |

## Key Findings

- **LLM financial reasoning is strong but imprecise**: gpt-4.1-mini handles directional and categorical financial questions well (~65-75% accuracy) but struggles with precise numerical extraction. This means RL observation spaces should pre-compute derived metrics rather than expecting agents to calculate them.
- **LLM zero-shot agents outperform random agents by ~15% on recovery rate**: Without any task-specific training, an LLM agent achieves ~45% unsecured recovery vs. ~30% for a random agent in restructuring negotiation. This establishes the baseline that RL post-training would improve upon.
- **Domain-specific prompt engineering closes accuracy gaps**: Chain-of-thought prompting with a CFA analyst persona improves accuracy on questions that zero-shot prompts fail, suggesting that system prompt design is critical for financial LLM agents.
- **Credit agreement analysis is automatable**: LLMs can reliably extract covenant terms, restricted payment baskets, and cross-default provisions from credit agreement text, enabling automated covenant monitoring for RL environment state tracking.

## Source Modules

- `src/prompts.py` — 6 financial reasoning prompt templates (capital structure analysis, restructuring negotiation, credit agreement review, distress signals, FinanceBench zero-shot and chain-of-thought)
- `src/llm_client.py` — `FinancialLLMClient` wrapper around OpenAI API with structured methods for capital structure analysis, negotiation advice, credit agreement review, and distress probability assessment
- `src/financebench.py` — FinanceBench dataset loader (HuggingFace with hardcoded fallback), multi-strategy response evaluator, and full benchmark runner

## Connection to distressed-credit-env

This repository is the **intelligence layer** that complements `distressed-credit-env` (the **environment layer**). Together they form a complete agentic RL system:

```
financial-ai-llm (this repo)          distressed-credit-env
┌─────────────────────────┐            ┌─────────────────────────┐
│  LLM Policy             │  action    │  RL Environment         │
│  - System prompt        │ ────────>  │  - NegotiationState     │
│  - Observation formatter│            │  - Reward function      │
│  - Action parser        │  obs       │  - Episode management   │
│  - Domain knowledge     │ <────────  │  - OpenEnv HTTP server  │
└─────────────────────────┘            └─────────────────────────┘
         │                                       │
         └───── GRPO Trainer (torchforge) ───────┘
                    gradient updates
```

- **Notebook 01** results inform what financial metrics the observation space should pre-compute
- **Notebook 02** demonstrates the data pipeline from SEC EDGAR to LLM analysis
- **Notebook 03** shows how credit agreement provisions become environment parameters
- **Notebook 04** implements the actual agent-environment bridge and motivates RL training

## Models Used

All experiments use **OpenAI gpt-4.1-mini**, selected for its balance of capability and cost:

- Input: ~$0.40 per 1M tokens
- Output: ~$1.60 per 1M tokens
- Typical notebook run: 20-50 API calls, ~$0.05-0.15 total cost

For RL post-training, we recommend open-weight models (Llama-3.1-8B or 70B) to enable gradient-based fine-tuning.

## Installation

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=your_key_here
```

See `.env.example` for details. Get your key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).