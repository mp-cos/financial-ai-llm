# Connection Guide

How this repository connects to themes.

## Project Architecture

This repository (`financial-ai-llm`) is the **intelligence layer** that complements `distressed-credit-env` (the **environment layer**). Together they form a complete agentic RL system for financial reasoning:

```
┌──────────────────────────────────────────────────────────────┐
│                    OpenEnv System                   │
│                                                              │
│  ┌─────────────────────┐      ┌─────────────────────────┐   │
│  │  financial-ai-llm   │      │  distressed-credit-env  │   │
│  │  (this repo)        │      │  (environment repo)     │   │
│  │                     │      │                         │   │
│  │  - LLM prompts      │ <--> │  - OpenEnv HTTP server  │   │
│  │  - Agent policy     │      │  - Negotiation state    │   │
│  │  - Financial tools  │      │  - Reward function      │   │
│  │  - Benchmarks       │      │  - Episode management   │   │
│  └─────────────────────┘      └─────────────────────────┘   │
│              │                            │                   │
│              └────── GRPO Training ───────┘                   │
│                   (torchforge / TRL)                          │
└──────────────────────────────────────────────────────────────┘
```

## Theme Connections

### Grounded Interaction

**Theme**: Agents that interact with real-world data and tools, not just synthetic benchmarks.

**Our implementation**:
- **Notebook 02** demonstrates LLMs reading and analyzing **real SEC filings** from the EDGAR database. The Chesapeake Energy case study uses actual 2019 10-K data — revenue figures, debt levels, risk factor disclosures — from a company that subsequently filed Chapter 11 in June 2020.
- **Notebook 03** shows LLMs extracting provisions from credit agreement text with realistic legal language, including leverage covenants, restricted payment baskets, and cross-default clauses.
- The RL environment's observation space is grounded in real financial concepts (leverage ratios, recovery rates, absolute priority rule) rather than abstract state variables. An agent must understand these concepts to perform well.

### Recursive Self-Improvement

**Theme**: Agents that improve their own performance through environment interaction.

**Our implementation**:
- **Notebook 04** demonstrates the full loop: an LLM agent plays the environment zero-shot (~45% recovery), and we show how GRPO training would improve its performance to ~60% recovery.
- The **learning curve simulation** (Section 4 of NB04) shows three phases of improvement:
  1. Learning to reject low initial offers (episodes 1-150)
  2. Learning optimal objection timing (episodes 150-500)
  3. Fine-tuning counter-proposal calibration (episodes 500+)
- The GRPO training loop pseudocode (Section 5 of NB04) shows the concrete implementation path using `torchforge` or `TRL`.
- Importantly, the improvement is **self-driven** — the agent learns from the environment's reward signal, not from human labels or demonstrations.

### Long-Horizon Planning

**Theme**: Agents that reason across multiple steps, managing trade-offs between short-term actions and long-term outcomes.

**Our implementation**:
- A restructuring negotiation is inherently a **multi-round, long-horizon planning problem**. Each episode spans up to 10 rounds (300 days of simulated bankruptcy), and the agent must:
  - **Time its objections** (2 allowed, each costs a round but improves leverage)
  - **Balance rejection and acceptance** (rejecting improves offers but wastes rounds; accepting too early leaves value on the table)
  - **Consider the court hearing deadline** (scheduled at round 8, creating urgency)
  - **Account for exclusivity expiration** (after round 6, alternative plans become possible)
- The reward function penalizes time (-5 per round), creating a genuine tension between **patience** (negotiate for better terms) and **urgency** (minimize time in bankruptcy).
- **Notebook 04** Section 3 analyzes whether the LLM agent exhibits long-horizon planning behavior — does it strategically sequence actions, or does it react round-by-round?

## Why This Matters

Traditional RL environments (Atari, MuJoCo, board games) are well-studied but disconnected from professional domains. Financial restructuring is a domain where:

1. **Domain knowledge is critical** — You can't play well without understanding bankruptcy law, capital structure priority, and negotiation dynamics
2. **Stakes are real** — Billions of dollars in restructuring value are allocated through these negotiations annually
3. **Data exists** — SEC filings, court dockets, and plan documents provide rich grounding data
4. **The action space is tractable** — 6 action types, 10 rounds, clear terminal states

This makes it an ideal testbed for the OpenEnv thesis: that RL post-training of LLMs on structured environments can produce agents that combine general language understanding with domain-specific strategic reasoning.

## Repository Map

| Repository | Role | Key Contribution |
|---|---|---|
| `financial-ai-llm` (this repo) | Intelligence layer | LLM agent policy, financial benchmarks, prompt engineering |
| `distressed-credit-env` | Environment layer | OpenEnv-compliant RL environment with HTTP server |
| `credit-market-analysis` | Data layer | SEC EDGAR data pipeline, financial metrics computation |
| `openenv-exploration` | Framework study | OpenEnv architecture deep-dive, custom environment prototypes |
