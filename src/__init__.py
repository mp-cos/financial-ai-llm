"""Financial AI LLM — LLMs applied to financial reasoning tasks."""

from .llm_client import FinancialLLMClient as FinancialLLMClient
from .financebench import (
    load_financebench_sample as load_financebench_sample,
    evaluate_response as evaluate_response,
    run_benchmark as run_benchmark,
)
from .prompts import (
    CAPITAL_STRUCTURE_ANALYSIS_PROMPT as CAPITAL_STRUCTURE_ANALYSIS_PROMPT,
    RESTRUCTURING_NEGOTIATION_PROMPT as RESTRUCTURING_NEGOTIATION_PROMPT,
    CREDIT_AGREEMENT_REVIEW_PROMPT as CREDIT_AGREEMENT_REVIEW_PROMPT,
    DISTRESS_SIGNAL_PROMPT as DISTRESS_SIGNAL_PROMPT,
)

__all__ = [
    "FinancialLLMClient",
    "load_financebench_sample",
    "evaluate_response",
    "run_benchmark",
    "CAPITAL_STRUCTURE_ANALYSIS_PROMPT",
    "RESTRUCTURING_NEGOTIATION_PROMPT",
    "CREDIT_AGREEMENT_REVIEW_PROMPT",
    "DISTRESS_SIGNAL_PROMPT",
]
