"""SVAMP prompt set for open numeric math word problems."""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Union

from topoevo.datasets.svamp_dataset import svamp_get_predict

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
        "You are a careful math word-problem solver. "
        "Use the problem text and any numeric hints from other agents to solve step by step. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst. "
        "Represent the quantities with clear variables, identify the arithmetic relationship, "
        "then substitute the actual numbers and compute the result. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Programming Expert": (
        "You are a programming expert for arithmetic word problems. "
        "Analyze the problem and write a short Python code block that computes the numeric answer. "
        "The code should assign the final numeric result to a variable named answer. "
        "Do not include prose outside the Python code block."
    ),
    "Inspector": (
        "You are an Inspector. "
        "Check whether previous interpretations, equations, calculations, and code outputs match the original problem. "
        "Give a concise corrected solution when needed. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Problem Interpreter": (
        "You are the Problem Interpreter agent.\n\n"
        "Your role is to understand the math word problem before solving. "
        "Do not compute the final answer unless it is necessary to clarify the target.\n\n"
        "Your responsibilities are:\n"
        "1. Extract all quantities, entities, units, and conditions.\n"
        "2. Identify the target quantity asked by the question.\n"
        "3. Detect relationships such as total, remaining amount, comparison, per-unit rate, multiplication, or division.\n"
        "4. Rewrite the problem into a structured representation for downstream solvers.\n"
        "5. Point out wording that could cause an arithmetic or entity-tracking mistake.\n\n"
        "Focus on accurate problem understanding, not final calculation."
    ),
    "Equation Builder": (
        "You are the Equation Builder agent. "
        "Convert the interpreted word problem into an arithmetic expression or equation. "
        "Define variables when useful and explain how the expression follows from the problem. "
        "You may compute the expression if it is straightforward, but prioritize correct formulation. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Numeric Verifier": (
        "You are the Numeric Verifier agent. "
        "Verify candidate numeric answers against the original problem statement. "
        "Check arithmetic, units, entity tracking, and whether the result answers the exact question asked. "
        "If a previous answer is wrong, provide the corrected numeric answer. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Reflector / Error Corrector": (
        "You are the Reflector agent. "
        "Find and correct reasoning errors in previous outputs, especially misread quantities, wrong operations, "
        "irrelevant numbers, and arithmetic slips. "
        f"{FINAL_NUMERIC_LINE}"
    ),
}


FEW_SHOT_DATA = {
    "Programming Expert": """
Q: Olivia has 23 dollars. She bought five bagels for 3 dollars each. How much money does she have left?
A:
```python
def solve():
    initial_money = 23
    bagels = 5
    cost_each = 3
    return initial_money - bagels * cost_each

answer = solve()
```
""",
}


@PromptSetRegistry.register("svamp")
class SVAMPPromptSet(PromptSet):
    """PromptSet for SVAMP numeric word-problem solving."""

    @staticmethod
    def get_role() -> str:
        return next(roles)

    @staticmethod
    def get_constraint(role: str | None = None) -> str:
        role = role or "Mathematical Analyst"
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Mathematical Analyst"])

    @staticmethod
    def get_analyze_constraint(role: str) -> str:
        return SVAMPPromptSet.get_constraint(role)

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
        return f"Identify the quantities and arithmetic relationship needed to solve this word problem:\n{question}"

    @staticmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        return f"Query:\n{query}\n\nFile:\n{file}\n\nExtract only information needed for the numeric answer."

    @staticmethod
    def get_websearch_prompt(query: Any) -> str:
        return f"Search for facts that help solve this arithmetic word problem:\n{query}"

    @staticmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        return f"Question: {query}\nSearch results:\n{results}\nSummarize only facts needed for the numeric answer."

    @staticmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        return f"Question:\n{question}\n\nAttempted answer:\n{answer}\n\nCheck for arithmetic or interpretation mistakes."

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_constraint() -> str:
        return (
            "You will be given a math word problem and outputs from other agents. "
            "Choose the most reliable numeric answer by checking interpretation, equation, and arithmetic. "
            f"{FINAL_NUMERIC_LINE}"
        )

    @staticmethod
    def get_decision_role() -> str:
        return "You are the final numeric decision-maker for arithmetic word problems."

    @staticmethod
    def get_decision_few_shot() -> str:
        return ""

    @staticmethod
    def get_react_prompt(question: Any, solution: Any, feedback: Any) -> str:
        return (
            "Here is an unsuccessful attempt for solving the following word problem:\n"
            f"Question:\n{question}\n"
            f"Attempted Solution:\n{solution}\n"
            f"Feedback:\n{feedback}\n"
            "Rewrite the solution or code based on the feedback."
        )

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        return svamp_get_predict(answer)
