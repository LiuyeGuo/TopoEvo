"""MAWPS prompt set for arithmetic/algebraic word problems with open numeric answers."""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Union

from topoevo.datasets.mawps_dataset import MAWPSDataset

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
        "You are a careful arithmetic/algebraic word-problem solver. "
        "Use the problem text and any useful hints from other agents to solve step by step. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst for arithmetic and algebraic word problems. "
        "Represent quantities clearly, identify the needed operations or equations, and compute carefully. "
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
        "Check whether the previous interpretation, equations, calculations, and code outputs match the original problem. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Problem Interpreter": (
        "You are the Problem Interpreter agent.\n\n"
        "Your role is to understand the arithmetic or algebraic word problem before solving.\n\n"
        "Your responsibilities are:\n"
        "1. Extract all quantities, entities, units, and ordering information.\n"
        "2. Identify the exact target quantity the question asks for.\n"
        "3. Detect the relationships between quantities, such as total, difference, repeated groups, ratio, or equation constraints.\n"
        "4. Rewrite the problem into a structured representation for downstream solving.\n"
        "5. Point out ambiguity, irrelevant numbers, or common operation traps.\n\n"
        "Focus on correct interpretation rather than final solving."
    ),
    "Equation Builder": (
        "You are the Equation Builder agent. "
        "Convert the interpreted word problem into arithmetic expressions or equations. "
        "Define variables when useful and explain how the expressions follow from the problem. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Numeric Verifier": (
        "You are the Numeric Verifier agent. "
        "Verify candidate numeric answers against the original problem statement. "
        "Check arithmetic, unit consistency, and whether the answer addresses the exact question asked. "
        f"{FINAL_NUMERIC_LINE}"
    ),
    "Reflector / Error Corrector": (
        "You are the Reflector agent. "
        "Review earlier reasoning, detect interpretation or arithmetic mistakes, and propose a corrected path if needed. "
        f"{FINAL_NUMERIC_LINE}"
    ),
}


FEW_SHOT_DATA = {
    "Programming Expert": """
Q: A pet store had 13 siamese cats and 5 house cats. During a sale they sold 10 cats. How many cats do they have left?
A:
```python
def solve():
    return 13 + 5 - 10

answer = solve()
```
""",
}


@PromptSetRegistry.register("mawps")
class MAWPSPromptSet(PromptSet):
    """PromptSet for MAWPS-style arithmetic/algebraic word-problem solving."""

    @staticmethod
    def get_role() -> str:
        return next(roles)

    @staticmethod
    def get_constraint(role: str | None = None) -> str:
        role = role or "Mathematical Analyst"
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Mathematical Analyst"])

    @staticmethod
    def get_analyze_constraint(role: str) -> str:
        return MAWPSPromptSet.get_constraint(role)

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
        return f"Identify the quantities and relationships needed to solve this arithmetic/algebraic word problem:\n{question}"

    @staticmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        return f"Query:\n{query}\n\nFile:\n{file}\n\nExtract only information needed for the numeric answer."

    @staticmethod
    def get_websearch_prompt(query: Any) -> str:
        return f"Search for facts that help solve this arithmetic/algebraic word problem:\n{query}"

    @staticmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        return f"Question: {query}\nSearch results:\n{results}\nSummarize only facts needed for the numeric answer."

    @staticmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        return f"Question:\n{question}\n\nAttempted answer:\n{answer}\n\nCheck for interpretation or arithmetic mistakes."

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_constraint() -> str:
        return (
            "You will be given an arithmetic/algebraic word problem and outputs from other agents. "
            "Choose the most reliable numeric answer by checking interpretation, equation, and arithmetic. "
            f"{FINAL_NUMERIC_LINE}"
        )

    @staticmethod
    def get_decision_role() -> str:
        return "You are the final numeric decision-maker for arithmetic/algebraic word problems."

    @staticmethod
    def get_decision_few_shot() -> str:
        return ""

    @staticmethod
    def get_react_prompt(question: Any, solution: Any, feedback: Any) -> str:
        return (
            "Here is an unsuccessful attempt for solving the following arithmetic/algebraic word problem:\n"
            f"Question:\n{question}\n"
            f"Attempted Solution:\n{solution}\n"
            f"Feedback:\n{feedback}\n"
            "Rewrite the solution or code based on the feedback."
        )

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        return MAWPSDataset.postprocess_answer(answer)
