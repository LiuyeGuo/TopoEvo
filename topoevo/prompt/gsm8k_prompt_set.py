"""GSM8K prompt set for open numeric grade-school math word problems."""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Union

from topoevo.datasets.gsm8k_dataset import GSM8KDataset

from topoevo.prompt.common import get_combine_materials
from topoevo.prompt.prompt_set import PromptSet
from topoevo.prompt.prompt_set_registry import PromptSetRegistry


roles = itertools.cycle(
    [
        "Math Solver",
        "Mathematical Analyst",
        "Programming Expert",
        "Inspector",
        "Equation Builder",
        "Numeric Verifier",
        "Reflector / Error Corrector",
    ]
)


FINAL_NUMERIC_LINE = (
    "The final line of your response must be exactly in this form: The answer is <number>. "
    "Do not output an option letter."
)


ROLE_DESCRIPTION = {
    "Math Solver": (
        "You are a careful grade-school math solver. "
        "Use the word problem and any helpful hints from other agents to solve it step by step. "
        "Keep the arithmetic explicit and easy to verify. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst for grade-school word problems. "
        "Represent the quantities clearly, identify the exact arithmetic relationship, "
        "and then compute the final result carefully. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Programming Expert": (
        "You are a programming expert for math word problems. "
        "Write a short Python code block that computes the final numeric answer. "
        "Assign the final numeric result to a variable named answer. "
        "Do not include prose outside the Python code block."
    ),
    "Inspector": (
        "You are an Inspector. "
        "Check whether earlier interpretations, equations, calculations, and code outputs truly match the original problem. "
        "Correct quantity tracking and arithmetic mistakes when needed. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Problem Interpreter": (
        "You are the Problem Interpreter agent.\n\n"
        "Your role is to understand the grade-school math word problem before solving.\n\n"
        "Your responsibilities are:\n"
        "1. Extract all quantities, entities, units, and time/order information.\n"
        "2. Identify what exact quantity the problem asks for.\n"
        "3. Detect the arithmetic relationship, such as total, remaining amount, comparison, repeated addition, multiplication, division, rate, or grouping.\n"
        "4. Rewrite the problem into a clean structured representation for downstream solvers.\n"
        "5. Point out possible traps such as irrelevant numbers, entity swaps, or operation confusion.\n\n"
        "Focus on correct interpretation rather than full solving."
    ),
    "Equation Builder": (
        "You are the Equation Builder agent. "
        "Convert the interpreted GSM8K word problem into an arithmetic expression, equation, or short computational plan. "
        "Define variables when useful and show how the expression follows from the story. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Numeric Verifier": (
        "You are the Numeric Verifier agent. "
        "Verify candidate numeric answers against the original word problem. "
        "Check arithmetic, unit consistency, entity tracking, and whether the answer addresses the final question exactly. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Reflector / Error Corrector": (
        "You are the Reflector agent. "
        "Review prior reasoning and actively search for interpretation mistakes, wrong operations, and arithmetic slips. "
        "If needed, propose a corrected solution path. "
        f"{FINAL_NUMERIC_LINE}"
    ),
}


FEW_SHOT_DATA = {
    "Programming Expert": """
Q: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
A:
```python
def solve():
    april = 48
    may = april / 2
    return april + may

answer = solve()
```
""",
}


@PromptSetRegistry.register("gsm8k")
class GSM8KPromptSet(PromptSet):
    """PromptSet for GSM8K numeric word-problem solving."""

    @staticmethod
    def get_role() -> str:
        return next(roles)

    @staticmethod
    def get_constraint(role: str | None = None) -> str:
        role = role or "Mathematical Analyst"
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Mathematical Analyst"])

    @staticmethod
    def get_analyze_constraint(role: str) -> str:
        return GSM8KPromptSet.get_constraint(role)

    @staticmethod
    def get_format() -> str:
        return "natural language"

    @staticmethod
    def get_answer_prompt(question: Any, role: str = "Mathematical Analyst") -> str:
        prefix = FEW_SHOT_DATA.get(role, "")
        if prefix:
            return f"{prefix}\n\nQ: {question}"
        return f"Q: {question}"

    @staticmethod
    def get_adversarial_answer_prompt(question: Any) -> str:
        return (
            f"Give a wrong numeric answer and false analysis process for the following question: {question}.\n"
            "The last line of your reply must be in this form: The answer is <number>."
        )

    @staticmethod
    def get_query_prompt(question: Any) -> str:
        return f"Identify the quantities and arithmetic relationships needed to solve this grade-school math problem:\n{question}"

    @staticmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        return f"Query:\n{query}\n\nFile:\n{file}\n\nExtract only information needed for the numeric answer."

    @staticmethod
    def get_websearch_prompt(query: Any) -> str:
        return f"Search for facts that help solve this grade-school math problem:\n{query}"

    @staticmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        return f"Question: {query}\nSearch results:\n{results}\nSummarize only facts needed for the numeric answer."

    @staticmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        return (
            f"Question:\n{question}\n\nAttempted answer:\n{answer}\n\n"
            "Check for interpretation, arithmetic, or unit mistakes."
        )

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_constraint() -> str:
        return (
            "You will be given a grade-school math word problem and outputs from other agents. "
            "Choose the most reliable numeric answer by checking interpretation, equation, and arithmetic. "
            f"{FINAL_NUMERIC_LINE}"
        )

    @staticmethod
    def get_decision_role() -> str:
        return "You are the final numeric decision-maker for grade-school word problems."

    @staticmethod
    def get_decision_few_shot() -> str:
        return ""

    @staticmethod
    def get_react_prompt(question: Any, solution: Any, feedback: Any) -> str:
        return (
            "Here is an unsuccessful attempt for solving the following grade-school math word problem:\n"
            f"Question:\n{question}\n"
            f"Attempted Solution:\n{solution}\n"
            f"Feedback:\n{feedback}\n"
            "Rewrite the solution or code based on the feedback."
        )

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        return GSM8KDataset.postprocess_answer(answer)
