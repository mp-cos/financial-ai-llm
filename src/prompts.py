"""Financial reasoning prompt templates for LLM evaluation and analysis."""

CAPITAL_STRUCTURE_ANALYSIS_PROMPT = """You are a senior credit analyst at a distressed debt hedge fund. You have been \
given the following financial data for {company_name}:

Revenue (LTM): ${revenue_mm}M
EBITDA (LTM): ${ebitda_mm}M
Total Debt: ${total_debt_mm}M
Cash: ${cash_mm}M
Net Leverage: {net_leverage:.1f}x
Interest Coverage: {interest_coverage:.1f}x

Task: {task}

Provide a structured analysis. Be specific about numbers. Flag any concerns."""

RESTRUCTURING_NEGOTIATION_PROMPT = """You are advising the Ad Hoc Committee of Senior Unsecured Noteholders in the \
Chapter 11 restructuring of {company_name}.

Current situation:
- Your client holds ${unsecured_face_mm}M face value of senior unsecured notes
- The debtor has proposed a plan offering {unsecured_recovery_pct:.0%} recovery
- The reorganization value is estimated at ${reorg_value_mm}M
- The liquidation value is estimated at ${liquidation_value_mm}M
- We are in round {round_number} of {max_rounds} negotiation rounds
- Secured lenders are: {secured_stance}

Question: {question}

Provide a specific recommendation with supporting analysis."""

CREDIT_AGREEMENT_REVIEW_PROMPT = """You are reviewing a credit agreement for a leveraged buyout. Extract and \
summarize the following provisions from the text below:

1. Financial maintenance covenants (leverage ratio, coverage ratio, etc.)
2. Restricted payments basket (what can the borrower pay to equity holders)
3. Permitted debt incurrence (what additional debt can be raised)
4. Change of control provisions
5. Cross-default provisions

Credit agreement text:
{text}

Provide a structured summary in table format."""

DISTRESS_SIGNAL_PROMPT = """Based on the following financial metrics, assess the probability of financial \
distress (defined as covenant breach, rating downgrade to CCC or below, or bankruptcy filing) \
within the next 12 months.

Company: {company_name}
Industry: {industry}
Net Leverage: {net_leverage:.1f}x (industry median: {industry_median_leverage:.1f}x)
Interest Coverage: {interest_coverage:.1f}x
Revenue Growth (YoY): {revenue_growth:.1%}
EBITDA Margin: {ebitda_margin:.1%}
Liquidity (months of cash burn): {liquidity_months:.1f}
Recent covenant headroom: {covenant_headroom:.1%}

Provide: (1) distress probability estimate (0-100%), (2) key risk factors, \
(3) early warning signals to monitor, (4) comparable distressed situations."""

FINANCEBENCH_ZERO_SHOT_PROMPT = """Answer the following question about {company}'s financial filings. \
Be precise with numbers. If the answer is a dollar amount, include the unit (millions, billions, etc.). \
If the answer is a percentage, include the % sign.

Question: {question}

Answer concisely and directly."""

FINANCEBENCH_COT_PROMPT = """You are a CFA charterholder with 10 years of credit analysis experience. \
Answer the following question about {company}'s financial filings.

Think step by step:
1. First, identify what financial metric or data point the question is asking about.
2. Extract the relevant numbers from your knowledge of the company's filings.
3. If calculation is needed, show your work clearly.
4. State your final answer precisely.

Question: {question}

Provide your step-by-step reasoning, then state your final answer on a new line starting with "ANSWER: "."""
