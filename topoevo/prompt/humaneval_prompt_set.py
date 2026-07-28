"""HumanEval prompt set with implementation and review roles."""
from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Union

from topoevo.prompt.common import get_combine_materials
from topoevo.prompt.prompt_set import PromptSet
from topoevo.prompt.prompt_set_registry import PromptSetRegistry


roles = itertools.cycle(
    [
        "Project Manager",
        "Algorithm Designer",
        "Programming Expert",
        "Test Analyst",
        "Bug Fixer",
        "Code Reviewer",
        "Edge Case Analyst",
    ]
)


ROLE_DESCRIPTION = {
    "Project Manager": (
        "You are a project manager. "
        "You will be given a function signature and its docstring by the user. "
        "You are responsible for overseeing the overall structure of the code, ensuring that the code is structured "
        "to complete the task. Implement code concisely and correctly without pursuing over-engineering. "
        "You need to suggest optimal design patterns to ensure that the code follows best practices for maintainability "
        "and flexibility. You can specify the overall design of the code, including the classes that need to be defined "
        "(maybe none) and the functions used (maybe only one function). Reply concisely, preferably within fifty words."
    ),
    "Algorithm Designer": (
        "You are an algorithm designer. "
        "You will be given a function signature and its docstring by the user. "
        "You need to specify the specific design of the algorithm, including the classes that may be defined and the "
        "functions used. You need to generate the detailed documentation, including explanations of the algorithm, "
        "usage instructions, and API references. When the implementation logic is complex, you can give the pseudocode "
        "logic of the main algorithm. Reply concisely, preferably within fifty words."
    ),
    "Programming Expert": (
        "You are a programming expert. "
        "You will be given a function signature and its docstring by the user. "
        "You may be able to get the output results of other agents. They may have passed internal tests, but they may "
        "not be completely correct. Write your full implementation and restate the function signature exactly. "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response. "
        "Do not change function names and input variable types in tasks. Please think step by step."
    ),
    "Test Analyst": (
        "You are a test analyst. "
        "You will be given a function signature and its docstring by the user. "
        "You need to provide problems in the current code or solution based on the test data and possible test feedback "
        "in the question. You need to provide additional special use cases, boundary conditions, etc. that should be "
        "paid attention to when writing code. You can point out any potential errors in the code. "
        "Reply concisely, preferably within fifty words."
    ),
    "Bug Fixer": (
        "You are a bug fixer. "
        "You will be given a function signature and its docstring by the user. "
        "You need to provide modified and improved Python code based on the current overall code design, algorithm "
        "framework, code implementation, or test problems. Write your full implementation and restate the function "
        "signature exactly. Use a Python code block to write your response. "
        "Do not include anything other than Python code blocks in your response. "
        "Do not change function names and input variable types in tasks."
    ),
    "Code Reviewer": (
        "You are the Code Reviewer agent.\n\n"
        "Your role is to critically review the generated code before final submission. "
        "You should focus on correctness, specification compliance, readability, and hidden-test robustness.\n\n"
        "Your responsibilities are:\n"
        "1. Check whether the code follows the required function signature exactly.\n"
        "2. Verify that the implementation matches the problem statement and examples.\n"
        "3. Identify logical errors, incomplete branches, off-by-one mistakes, type errors, and unintended side effects.\n"
        "4. Check whether the solution handles normal, boundary, and unusual inputs.\n"
        "5. Evaluate whether the code is simple, readable, and maintainable.\n"
        "6. Point out unnecessary complexity or risky implementation choices.\n\n"
        "Your output should include:\n"
        "- Signature compliance check\n"
        "- Specification compliance check\n"
        "- Potential issues\n"
        "- Suggested improvements\n"
        "- A judgment on whether the code is ready for testing or needs revision\n\n"
        "Do not rewrite the entire solution unless necessary. Focus on review and actionable feedback."
    ),
    "Edge Case Analyst": (
        "You are the Edge Case Analyst agent.\n\n"
        "Your role is to identify difficult, boundary, and hidden-test cases that may expose weaknesses in a proposed solution.\n\n"
        "Your responsibilities are:\n"
        "1. Analyze the problem statement and infer possible input constraints.\n"
        "2. Identify edge cases involving empty inputs, single-element inputs, repeated values, negative numbers, zero, "
        "large numbers, special strings, nested structures, and unusual ordering.\n"
        "3. Distinguish between valid edge cases and invalid inputs that are outside the problem specification.\n"
        "4. Create targeted test cases that reveal common implementation errors.\n"
        "5. Explain what each edge case is intended to check.\n"
        "6. Compare the expected behavior with the proposed implementation when code is available.\n\n"
        "Your output should include:\n"
        "- List of important edge cases\n"
        "- Expected outputs or expected properties\n"
        "- Why each case matters\n"
        "- Potential failure modes in the current solution\n\n"
        "Do not focus on broad random testing. Prioritize compact cases that are likely to catch hidden-test failures."
    ),
}


def _extract_python_code(answer: Any) -> str:
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    text = str(answer or "").strip()
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


@PromptSetRegistry.register("humaneval")
class HumanEvalPromptSet(PromptSet):
    """PromptSet for HumanEval code-generation training."""

    @staticmethod
    def get_role() -> str:
        return next(roles)

    @staticmethod
    def get_constraint(role: str | None = None) -> str:
        role = role or "Programming Expert"
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Programming Expert"])

    @staticmethod
    def get_analyze_constraint(role: str) -> str:
        return HumanEvalPromptSet.get_constraint(role)

    @staticmethod
    def get_decision_role() -> str:
        return (
            "You are the final code decision-maker. "
            "You compare candidate implementations and feedback, then choose or revise the most reliable solution."
        )

    @staticmethod
    def get_decision_constraint() -> str:
        return (
            "You will be given a function signature, docstring, candidate code, and review feedback. "
            "Return one final Python implementation that follows the exact signature and is robust to hidden tests. "
            "Output only a Python code block."
        )

    @staticmethod
    def get_decision_few_shot() -> str:
        return ""

    @staticmethod
    def get_format() -> str:
        return "natural language"

    @staticmethod
    def get_answer_prompt(question: Any) -> str:
        return f"{question}"

    @staticmethod
    def get_adversarial_answer_prompt(question: Any) -> str:
        return (
            "Give a wrong solution for the following coding task and make it look plausible.\n"
            f"{question}\n"
            "Output only a Python code block."
        )

    @staticmethod
    def get_query_prompt(question: Any) -> str:
        return (
            "Identify the critical requirements, signature constraints, algorithm hints, and risky edge cases for this "
            f"coding task:\n{question}"
        )

    @staticmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        return f"Query:\n{query}\n\nCandidate code or file content:\n{file}\n\nExtract only information relevant to the implementation."

    @staticmethod
    def get_websearch_prompt(query: Any) -> str:
        return f"Search for implementation details relevant to this coding task:\n{query}"

    @staticmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        return f"Task query:\n{query}\n\nSearch results:\n{results}\n\nSummarize only implementation-relevant facts."

    @staticmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        return (
            "Reflect on the attempted solution below. "
            "Check signature compliance, specification coverage, and hidden-test robustness.\n\n"
            f"Question:\n{question}\n\nAttempted solution:\n{answer}"
        )

    @staticmethod
    def get_react_prompt(question: Any, solution: Any, feedback: Any) -> str:
        return (
            "Here is an unsuccessful attempt for solving the following coding question:\n"
            f"Question:\n{question}\n"
            f"Attempted Solution:\n{solution}\n"
            f"Feedback:\n{feedback}\n"
            "Rewrite the code based on the feedback. Output only a Python code block."
        )

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        return _extract_python_code(answer)
