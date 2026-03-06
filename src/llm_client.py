"""OpenAI client wrapper with financial reasoning prompts."""

import re
import time
from typing import TypedDict

from .prompts import (
    CAPITAL_STRUCTURE_ANALYSIS_PROMPT,
    RESTRUCTURING_NEGOTIATION_PROMPT,
    CREDIT_AGREEMENT_REVIEW_PROMPT,
    DISTRESS_SIGNAL_PROMPT,
)


class _CallLogEntry(TypedDict):
    prompt: str
    response: str
    tokens: int
    latency_ms: int


class FinancialLLMClient:
    """Wrapper around OpenAI API for financial reasoning tasks."""

    def __init__(self, model: str = "gpt-4.1-mini"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.call_log: list[_CallLogEntry] = []

    def analyze_capital_structure(
        self,
        company_name: str,
        revenue_mm: float,
        ebitda_mm: float,
        total_debt_mm: float,
        cash_mm: float,
        task: str,
    ) -> str:
        """Use CAPITAL_STRUCTURE_ANALYSIS_PROMPT to analyze a company."""
        net_leverage = (total_debt_mm - cash_mm) / ebitda_mm if ebitda_mm > 0 else float("inf")
        interest_coverage = ebitda_mm / (total_debt_mm * 0.06) if total_debt_mm > 0 else float("inf")

        prompt = CAPITAL_STRUCTURE_ANALYSIS_PROMPT.format(
            company_name=company_name,
            revenue_mm=revenue_mm,
            ebitda_mm=ebitda_mm,
            total_debt_mm=total_debt_mm,
            cash_mm=cash_mm,
            net_leverage=net_leverage,
            interest_coverage=interest_coverage,
            task=task,
        )
        return self._call(
            system_prompt="You are a senior credit analyst specializing in distressed debt.",
            user_prompt=prompt,
        )

    def advise_negotiation(
        self,
        company_name: str,
        unsecured_face_mm: float,
        unsecured_recovery_pct: float,
        reorg_value_mm: float,
        liquidation_value_mm: float,
        round_number: int,
        max_rounds: int,
        secured_stance: str,
        question: str,
    ) -> str:
        """Use RESTRUCTURING_NEGOTIATION_PROMPT to advise on negotiation."""
        prompt = RESTRUCTURING_NEGOTIATION_PROMPT.format(
            company_name=company_name,
            unsecured_face_mm=unsecured_face_mm,
            unsecured_recovery_pct=unsecured_recovery_pct,
            reorg_value_mm=reorg_value_mm,
            liquidation_value_mm=liquidation_value_mm,
            round_number=round_number,
            max_rounds=max_rounds,
            secured_stance=secured_stance,
            question=question,
        )
        return self._call(
            system_prompt="You are a restructuring advisor at a leading investment bank.",
            user_prompt=prompt,
        )

    def review_credit_agreement(self, text: str) -> str:
        """Use CREDIT_AGREEMENT_REVIEW_PROMPT to extract key provisions."""
        prompt = CREDIT_AGREEMENT_REVIEW_PROMPT.format(text=text)
        return self._call(
            system_prompt="You are a leveraged finance attorney reviewing credit documents.",
            user_prompt=prompt,
        )

    def assess_distress_probability(
        self,
        company_name: str,
        industry: str,
        net_leverage: float,
        interest_coverage: float,
        revenue_growth: float,
        ebitda_margin: float,
        liquidity_months: float,
        covenant_headroom: float,
    ) -> dict:
        """Use DISTRESS_SIGNAL_PROMPT and parse the response into a structured dict."""
        industry_medians = {
            "Retail": 3.5, "Energy": 3.0, "Technology": 2.0,
            "Healthcare": 3.0, "Real Estate": 5.0, "Media": 4.0,
        }
        industry_median_leverage = industry_medians.get(industry, 3.5)

        prompt = DISTRESS_SIGNAL_PROMPT.format(
            company_name=company_name,
            industry=industry,
            net_leverage=net_leverage,
            interest_coverage=interest_coverage,
            revenue_growth=revenue_growth,
            ebitda_margin=ebitda_margin,
            liquidity_months=liquidity_months,
            covenant_headroom=covenant_headroom,
            industry_median_leverage=industry_median_leverage,
        )
        raw = self._call(
            system_prompt="You are a credit risk analyst at a major rating agency.",
            user_prompt=prompt,
        )

        # Parse structured response
        result = {
            "probability": self._extract_probability(raw),
            "risk_factors": self._extract_list_section(raw, "risk factor"),
            "signals": self._extract_list_section(raw, "early warning|signal|monitor"),
            "comparables": self._extract_list_section(raw, "comparable|similar"),
            "raw_response": raw,
        }
        return result

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Make an API call and log it."""
        start = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        latency_ms = (time.time() - start) * 1000
        result = response.choices[0].message.content or ""
        usage_tokens = response.usage.total_tokens if response.usage is not None else 0
        self.call_log.append({
            "prompt": user_prompt[:100],
            "response": result[:100],
            "tokens": int(usage_tokens),
            "latency_ms": round(latency_ms),
        })
        return result

    def get_usage_summary(self) -> dict:
        """Return total tokens used and estimated cost."""
        total_tokens = sum(entry["tokens"] for entry in self.call_log)
        # gpt-4.1-mini pricing: ~$0.40/1M input + $1.60/1M output (approximate)
        estimated_cost = total_tokens * 0.001 / 1000  # rough estimate
        return {
            "total_calls": len(self.call_log),
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(estimated_cost, 4),
            "avg_tokens_per_call": round(total_tokens / max(len(self.call_log), 1)),
            "avg_latency_ms": round(
                sum(e.get("latency_ms", 0) for e in self.call_log)
                / max(len(self.call_log), 1)
            ),
        }

    @staticmethod
    def _extract_probability(text: str) -> float:
        """Extract a probability percentage from LLM response."""
        patterns = [
            r"(\d{1,3})(?:\.\d+)?%",
            r"probability[:\s]+(\d{1,3})",
            r"(\d{1,3})\s*(?:percent|out of 100)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                val = float(match.group(1))
                if 0 <= val <= 100:
                    return val
        return 50.0  # Default if parsing fails

    @staticmethod
    def _extract_list_section(text: str, section_pattern: str) -> list:
        """Extract bullet points near a section header."""
        lines = text.split("\n")
        in_section = False
        items = []
        for line in lines:
            if re.search(section_pattern, line, re.IGNORECASE):
                in_section = True
                continue
            if in_section:
                stripped = line.strip()
                if stripped.startswith(("-", "*", "•")) or re.match(r"^\d+[.)]\s", stripped):
                    # Clean the bullet point
                    item = re.sub(r"^[-*•]\s*|\d+[.)]\s*", "", stripped).strip()
                    if item:
                        items.append(item)
                elif stripped == "":
                    if items:
                        break  # End of section
                elif not stripped.startswith(("-", "*", "•")) and len(items) > 0:
                    break
        return items[:5]  # Cap at 5 items
