"""FinanceBench dataset loader and evaluator."""

import re
import time
from typing import Optional

import pandas as pd


def load_financebench_sample(n: int = 20) -> pd.DataFrame:
    """Load a sample of FinanceBench questions.

    Tries HuggingFace datasets first; falls back to hardcoded sample.
    """
    try:
        from datasets import load_dataset

        dataset = load_dataset("PatronusAI/financebench", split="train")
        df = pd.DataFrame(dataset)

        # Standardize column names
        col_map = {}
        for col in df.columns:
            col_lower = col.lower()
            if "question" in col_lower and "id" not in col_lower:
                col_map[col] = "question"
            elif "answer" in col_lower:
                col_map[col] = "answer"
            elif "company" in col_lower or "ticker" in col_lower:
                col_map[col] = "company"
            elif "doc" in col_lower or "filing" in col_lower:
                col_map[col] = "doc_type"
            elif "evidence" in col_lower or "context" in col_lower:
                col_map[col] = "evidence_text"
            elif "year" in col_lower or "period" in col_lower:
                col_map[col] = "fiscal_year"

        if col_map:
            df = df.rename(columns=col_map)

        # Ensure required columns exist
        for col in ["question", "answer", "company", "doc_type"]:
            if col not in df.columns:
                df[col] = "N/A"

        if "question_id" not in df.columns:
            df["question_id"] = [f"FB_{i:03d}" for i in range(len(df))]
        if "fiscal_year" not in df.columns:
            df["fiscal_year"] = "N/A"
        if "evidence_text" not in df.columns:
            df["evidence_text"] = ""

        # Sample n questions
        if len(df) > n:
            df = df.sample(n=n, random_state=42).reset_index(drop=True)

        return df[["question_id", "question", "answer", "company",
                    "fiscal_year", "doc_type", "evidence_text"]]

    except Exception:
        return _hardcoded_sample(n)


def _hardcoded_sample(n: int = 20) -> pd.DataFrame:
    """Hardcoded sample of FinanceBench-style questions."""
    questions = [
        {
            "question_id": "FB_001",
            "question": "What was Apple's total revenue for fiscal year 2023?",
            "answer": "$383.3 billion",
            "company": "Apple",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_002",
            "question": "What was Microsoft's gross profit margin for fiscal year 2023?",
            "answer": "69.3%",
            "company": "Microsoft",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_003",
            "question": "Did Amazon's operating income increase or decrease from 2022 to 2023?",
            "answer": "Increased significantly, from $12.2 billion to $36.9 billion",
            "company": "Amazon",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "comparative",
        },
        {
            "question_id": "FB_004",
            "question": "What was Tesla's total long-term debt as of December 31, 2023?",
            "answer": "Approximately $2.9 billion",
            "company": "Tesla",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_005",
            "question": "What was JPMorgan Chase's return on equity (ROE) for 2023?",
            "answer": "17%",
            "company": "JPMorgan Chase",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_006",
            "question": "What was Alphabet's total number of employees at the end of 2023?",
            "answer": "Approximately 182,502",
            "company": "Alphabet",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_007",
            "question": "What was Meta's capital expenditure in fiscal year 2023?",
            "answer": "Approximately $28.1 billion",
            "company": "Meta",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_008",
            "question": "What segment contributed the most revenue for Amazon in 2023?",
            "answer": "North America segment, with approximately $352.8 billion",
            "company": "Amazon",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "categorical",
        },
        {
            "question_id": "FB_009",
            "question": "What was Walmart's comparable store sales growth in the US for fiscal year 2024 (ending Jan 2024)?",
            "answer": "Approximately 4.9%",
            "company": "Walmart",
            "fiscal_year": "2024",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_010",
            "question": "Did Netflix's subscriber count grow or shrink in 2023?",
            "answer": "Grew, ending 2023 with approximately 260.8 million paid memberships",
            "company": "Netflix",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "comparative",
        },
        {
            "question_id": "FB_011",
            "question": "What was Johnson & Johnson's total R&D expense in 2023?",
            "answer": "Approximately $15.1 billion",
            "company": "Johnson & Johnson",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_012",
            "question": "What was ExxonMobil's free cash flow for fiscal year 2023?",
            "answer": "Approximately $36.1 billion",
            "company": "ExxonMobil",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_013",
            "question": "What was Bank of America's net interest income in 2023?",
            "answer": "Approximately $56.9 billion",
            "company": "Bank of America",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_014",
            "question": "Is Nvidia's data center segment larger than its gaming segment by revenue in fiscal year 2024?",
            "answer": "Yes, data center revenue was approximately $47.5 billion vs gaming at $10.4 billion",
            "company": "Nvidia",
            "fiscal_year": "2024",
            "doc_type": "10-K",
            "question_type": "comparative",
        },
        {
            "question_id": "FB_015",
            "question": "What was Pfizer's total revenue in 2023?",
            "answer": "Approximately $58.5 billion",
            "company": "Pfizer",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_016",
            "question": "What was Costco's membership fee revenue in fiscal year 2023?",
            "answer": "Approximately $4.6 billion",
            "company": "Costco",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_017",
            "question": "What was Disney's total segment operating income for fiscal year 2023?",
            "answer": "Approximately $12.0 billion",
            "company": "Disney",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_018",
            "question": "What type of audit opinion did Berkshire Hathaway receive in its 2023 10-K?",
            "answer": "Unqualified (clean) audit opinion",
            "company": "Berkshire Hathaway",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "categorical",
        },
        {
            "question_id": "FB_019",
            "question": "What was UnitedHealth Group's medical care ratio for 2023?",
            "answer": "Approximately 83.2%",
            "company": "UnitedHealth Group",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "numerical",
        },
        {
            "question_id": "FB_020",
            "question": "Did Coca-Cola's organic revenue grow in 2023 compared to 2022?",
            "answer": "Yes, organic revenue grew approximately 12%",
            "company": "Coca-Cola",
            "fiscal_year": "2023",
            "doc_type": "10-K",
            "question_type": "comparative",
        },
    ]

    df = pd.DataFrame(questions[:n])
    if "evidence_text" not in df.columns:
        df["evidence_text"] = ""
    return df


def evaluate_response(predicted: str, ground_truth: str, question_type: str = "numerical") -> dict:
    """Evaluate a model response against ground truth.

    For numerical questions: extract numbers and compute relative error.
    For categorical/comparative: check semantic overlap.
    """
    if not predicted or not ground_truth:
        return {"correct": False, "score": 0.0, "error_type": "empty_response"}

    predicted_lower = predicted.lower().strip()
    truth_lower = ground_truth.lower().strip()

    if question_type == "numerical":
        pred_nums = _extract_numbers(predicted)
        truth_nums = _extract_numbers(ground_truth)

        if not truth_nums:
            # Fall back to text matching
            return _text_match(predicted_lower, truth_lower)

        if not pred_nums:
            return {"correct": False, "score": 0.0, "error_type": "no_number_extracted"}

        # Find the best match among extracted numbers
        truth_val = truth_nums[0]
        best_error = float("inf")
        for pred_val in pred_nums:
            if truth_val != 0:
                rel_error = abs(pred_val - truth_val) / abs(truth_val)
            else:
                rel_error = abs(pred_val - truth_val)
            best_error = min(best_error, rel_error)

        correct = best_error < 0.10  # Within 10% is correct
        score = max(0.0, 1.0 - best_error)
        error_type = None if correct else "numerical_error"
        return {"correct": correct, "score": round(score, 3), "error_type": error_type}

    elif question_type == "comparative":
        # Check directional agreement
        increase_words = {"increase", "grew", "grow", "higher", "larger", "more", "yes", "up", "gain"}
        decrease_words = {"decrease", "shrink", "shrank", "lower", "smaller", "less", "no", "down", "loss", "decline"}

        pred_direction = _get_direction(predicted_lower, increase_words, decrease_words)
        truth_direction = _get_direction(truth_lower, increase_words, decrease_words)

        if pred_direction and truth_direction:
            correct = pred_direction == truth_direction
            score = 1.0 if correct else 0.0
            error_type = None if correct else "directional_error"
            return {"correct": correct, "score": score, "error_type": error_type}

        return _text_match(predicted_lower, truth_lower)

    else:  # categorical
        return _text_match(predicted_lower, truth_lower)


def _extract_numbers(text: str) -> list:
    """Extract numerical values from text, handling billions/millions."""
    text = text.replace(",", "").replace("$", "")
    numbers = []

    # Match numbers with scale words
    for match in re.finditer(r"([\d.]+)\s*(billion|million|trillion|%|percent)", text, re.IGNORECASE):
        val = float(match.group(1))
        scale = match.group(2).lower()
        if scale == "trillion":
            val *= 1000
        elif scale == "billion":
            pass  # Keep as billions
        elif scale == "million":
            val /= 1000  # Convert to billions for comparison
        elif scale in ("%", "percent"):
            pass  # Keep as percentage
        numbers.append(val)

    # If no scale words found, extract plain numbers
    if not numbers:
        for match in re.finditer(r"(\d+\.?\d*)", text):
            numbers.append(float(match.group(1)))

    return numbers


def _get_direction(text: str, increase_words: set, decrease_words: set) -> Optional[str]:
    """Determine if text indicates increase or decrease."""
    words = set(text.split())
    has_increase = bool(words & increase_words)
    has_decrease = bool(words & decrease_words)
    if has_increase and not has_decrease:
        return "increase"
    if has_decrease and not has_increase:
        return "decrease"
    return None


def _text_match(predicted: str, truth: str) -> dict:
    """Simple text overlap scoring."""
    pred_words = set(predicted.split())
    truth_words = set(truth.split())

    if not truth_words:
        return {"correct": False, "score": 0.0, "error_type": "empty_truth"}

    overlap = len(pred_words & truth_words) / len(truth_words)
    correct = overlap > 0.5
    return {
        "correct": correct,
        "score": round(overlap, 3),
        "error_type": None if correct else "low_text_overlap",
    }


def run_benchmark(
    client,
    questions: pd.DataFrame,
    prompt_template: Optional[str] = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Run the LLM on all questions and return results.

    Args:
        client: FinancialLLMClient instance.
        questions: DataFrame with question, answer, company columns.
        prompt_template: Optional custom prompt template (must have {company}, {question} placeholders).
        verbose: Print each Q&A pair.

    Returns:
        DataFrame with columns: question_id, question, ground_truth, predicted,
        correct, score, error_type, latency_ms.
    """
    from .prompts import FINANCEBENCH_ZERO_SHOT_PROMPT

    if prompt_template is None:
        prompt_template = FINANCEBENCH_ZERO_SHOT_PROMPT

    results = []
    for _, row in questions.iterrows():
        prompt = prompt_template.format(
            company=row.get("company", "the company"),
            question=row["question"],
        )

        start = time.time()
        try:
            response = client._call(
                system_prompt="You are a financial analyst answering questions about public company filings.",
                user_prompt=prompt,
            )
        except Exception as e:
            response = f"ERROR: {e}"
        latency_ms = (time.time() - start) * 1000

        question_type = row.get("question_type", "numerical")
        evaluation = evaluate_response(response, row["answer"], question_type)

        result = {
            "question_id": row.get("question_id", ""),
            "question": row["question"],
            "company": row.get("company", ""),
            "ground_truth": row["answer"],
            "predicted": response,
            "correct": evaluation["correct"],
            "score": evaluation["score"],
            "error_type": evaluation["error_type"],
            "question_type": question_type,
            "latency_ms": round(latency_ms),
        }
        results.append(result)

        if verbose:
            status = "CORRECT" if evaluation["correct"] else "WRONG"
            print(f"  [{status}] {row['question'][:60]}...")

    return pd.DataFrame(results)
