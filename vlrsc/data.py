"""Dataset loaders + prompt builders for GSM8K, MATH-500, HumanEval.

All loaders return a List[Problem] with a uniform schema:
    id (str), question (str), gold_answer (str), meta (dict)
    For HumanEval we also include: prompt_fn (str), test (str), entry_point (str).

Prompts are short; all methods share the same prompt so that compute comparisons
are fair.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import load_dataset  # type: ignore


# ═══════════════════════════════════════════════════════════════════════════
# Data schema
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Problem:
    id: str
    question: str
    gold_answer: str
    meta: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# GSM8K
# ═══════════════════════════════════════════════════════════════════════════

GSM8K_SYSTEM = (
    "You are a careful math tutor. Solve the problem step by step, "
    "showing your reasoning, then give the final numeric answer on its own line "
    "after the token '####'."
)

GSM8K_USER_TMPL = (
    "Question: {q}\n"
    "Let's think step by step, then write the final numeric answer after '####'."
)


def build_gsm8k_prompt(tokenizer, q: str) -> str:
    """Use chat template if available, else a plain instruct format."""
    user_msg = GSM8K_USER_TMPL.format(q=q)
    messages = [
        {"role": "system", "content": GSM8K_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"[SYSTEM]\n{GSM8K_SYSTEM}\n[USER]\n{user_msg}\n[ASSISTANT]\n"


def load_gsm8k(split: str = "test", max_problems: Optional[int] = None) -> List[Problem]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    problems: List[Problem] = []
    for i, ex in enumerate(ds):
        if max_problems is not None and i >= max_problems:
            break
        # ex["answer"] ends with "#### <num>"
        gold = ex["answer"].split("####")[-1].strip()
        problems.append(Problem(
            id=f"gsm8k/{split}/{i}",
            question=ex["question"].strip(),
            gold_answer=gold,
            meta={"full_reference": ex["answer"]},
        ))
    return problems


# ═══════════════════════════════════════════════════════════════════════════
# MATH-500 (HuggingFaceH4 subset — the community standard test set)
# ═══════════════════════════════════════════════════════════════════════════

MATH_SYSTEM = (
    "You are an expert mathematician. Solve the problem step by step, "
    "then present the final answer inside \\boxed{ }."
)
MATH_USER_TMPL = (
    "Problem: {q}\n"
    "Reason step by step, then give the final answer as \\boxed{{...}}."
)


def build_math_prompt(tokenizer, q: str) -> str:
    messages = [
        {"role": "system", "content": MATH_SYSTEM},
        {"role": "user", "content": MATH_USER_TMPL.format(q=q)},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"[SYSTEM]\n{MATH_SYSTEM}\n[USER]\n{messages[1]['content']}\n[ASSISTANT]\n"


def load_math500(split: str = "test", max_problems: Optional[int] = None) -> List[Problem]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split=split)
    problems: List[Problem] = []
    for i, ex in enumerate(ds):
        if max_problems is not None and i >= max_problems:
            break
        problems.append(Problem(
            id=f"math500/{split}/{i}",
            question=ex["problem"].strip(),
            gold_answer=str(ex.get("answer", ex.get("solution", ""))).strip(),
            meta={
                "level":   ex.get("level"),
                "subject": ex.get("subject"),
                "solution": ex.get("solution", ""),
            },
        ))
    return problems


# ═══════════════════════════════════════════════════════════════════════════
# HumanEval
# ═══════════════════════════════════════════════════════════════════════════

HUMAN_EVAL_SYSTEM = (
    "You are an expert Python programmer. Complete the function below. "
    "Return ONLY valid Python code — no markdown fences, no explanation. "
    "The returned code must contain the complete function definition."
)

HUMAN_EVAL_USER_TMPL = (
    "Here is the function signature and docstring:\n\n"
    "```python\n{prompt}```\n\n"
    "Write the complete function implementation."
)


def build_humaneval_prompt(tokenizer, problem_prompt: str) -> str:
    messages = [
        {"role": "system", "content": HUMAN_EVAL_SYSTEM},
        {"role": "user", "content": HUMAN_EVAL_USER_TMPL.format(prompt=problem_prompt)},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"[SYSTEM]\n{HUMAN_EVAL_SYSTEM}\n[USER]\n{messages[1]['content']}\n[ASSISTANT]\n"


def load_humaneval(max_problems: Optional[int] = None) -> List[Problem]:
    ds = load_dataset("openai_humaneval", split="test")
    problems: List[Problem] = []
    for i, ex in enumerate(ds):
        if max_problems is not None and i >= max_problems:
            break
        problems.append(Problem(
            id=ex["task_id"],
            question=ex["prompt"],      # the function signature + docstring
            gold_answer=ex["canonical_solution"],
            meta={
                "prompt_fn":   ex["prompt"],
                "test":        ex["test"],
                "entry_point": ex["entry_point"],
            },
        ))
    return problems


# ═══════════════════════════════════════════════════════════════════════════
# Unified dispatch
# ═══════════════════════════════════════════════════════════════════════════

def load_dataset_by_name(name: str, **kwargs) -> List[Problem]:
    name = name.lower()
    if name == "gsm8k":
        return load_gsm8k(**kwargs)
    if name in ("math", "math500"):
        return load_math500(**kwargs)
    if name == "humaneval":
        return load_humaneval(**kwargs)
    raise ValueError(f"Unknown dataset: {name}")


def build_prompt(name: str, tokenizer, question: str) -> str:
    name = name.lower()
    if name == "gsm8k":
        return build_gsm8k_prompt(tokenizer, question)
    if name in ("math", "math500"):
        return build_math_prompt(tokenizer, question)
    if name == "humaneval":
        return build_humaneval_prompt(tokenizer, question)
    raise ValueError(f"Unknown dataset: {name}")
