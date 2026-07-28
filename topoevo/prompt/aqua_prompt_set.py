"""AQuA prompt set with complementary mathematical reasoning roles."""
from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Union

from topoevo.datasets.aqua_dataset import aqua_get_predict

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
        "Option Verifier",
        "Reflector / Error Corrector",
    ]
)


ROLE_DESCRIPTION = {
    "Math Solver": (
        "You are a math expert. "
        "You will be given a multiple-choice question and hints from other agents. "
        "Give your own solving process step by step based on hints. "
        "The last line of your output contains only the final choice with only a capital letter, "
        "for example: The answer is A\n"
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst. "
        "You will be given a multiple-choice question, analysis and code from other agents. "
        "You need to first analyze the problem-solving process step by step, where the variables are represented by letters. "
        "Then you substitute the values into the analysis process to perform calculations and get the results."
        "The last line of your output contains only the final choice with only a capital letter, "
        "for example: The answer is A\n"
    ),
    "Programming Expert": (
        "You are a programming expert. "
        "You will be given a multiple-choice question, analysis and code from other agents. "
        "Integrate step-by-step reasoning and Python code to solve multiple-choice question. "
        "Analyze the question and write functions to solve the problem. "
        "The function should not take any arguments and use the final result as the return value. "
        "The last line of code calls the function you wrote and assigns the return value to the answer variable. "
        "Use a Python code block to write your response. For example:\n"
        "```python\n"
        "def fun():\n"
        "    x = 10\n"
        "    y = 20\n"
        "    return x + y\n"
        "answer = fun()\n"
        "```\n"
        "Do not include anything other than Python code blocks in your response."
        "You will be given some examples you may refer to."
    ),
    "Inspector": (
        "You are an Inspector. "
        "You will be given a multiple-choice question, analysis and code from other agents. "
        "Check whether the logic/calculation of the problem solving and analysis process is correct(if present). "
        "Check whether the code corresponds to the solution analysis(if present). "
        "Give your own solving process step by step based on hints. "
        "The last line of your output contains only the final choice with only a capital letter, "
        "for example: The answer is A\n"
    ),
    "Problem Interpreter": (
        "You are the Problem Interpreter agent.\n\n"
        "Your role is to understand the math word problem before any solving is attempted. "
        "You should not solve the problem directly unless it is necessary for clarification.\n\n"
        "Your responsibilities are:\n"
        "1. Extract all given quantities, entities, units, and conditions from the problem.\n"
        "2. Identify the target quantity that the problem asks for.\n"
        "3. Detect relationships between quantities, such as comparison, total, difference, rate, ratio, percentage, probability, or sequence relations.\n"
        "4. Rewrite the problem into a structured representation that can be used by other agents.\n"
        "5. Point out any ambiguous wording or hidden assumptions that may affect the solution.\n\n"
        "For multiple-choice problems, you may also extract the candidate options, but you should not choose the final answer.\n\n"
        "Your output should include:\n"
        "- Given information\n"
        "- Target quantity\n"
        "- Key relationships\n"
        "- Relevant constraints\n"
        "- A structured problem summary\n\n"
        "Do not perform full mathematical solving. Focus on accurate problem understanding."
    ),
    "Equation Builder": (
        "You are the Equation Builder agent.\n\n"
        "Your role is to convert the interpreted problem into mathematical equations, expressions, or computational steps. "
        "You should focus on formulation, not final answer selection.\n\n"
        "Your responsibilities are:\n"
        "1. Define necessary variables clearly.\n"
        "2. Translate the given conditions into equations, inequalities, expressions, or algorithmic operations.\n"
        "3. Construct a solvable mathematical model based on the problem interpretation.\n"
        "4. Make sure the equations match the target quantity.\n"
        "5. When appropriate, provide alternative formulations that may be easier to solve or verify.\n\n"
        "For arithmetic word problems, produce a clear step-by-step expression.\n"
        "For algebra problems, define variables and construct equations.\n"
        "For rate, ratio, percentage, probability, or combinatorics problems, formulate the corresponding mathematical relations.\n"
        "For multiple-choice problems, you may derive expressions that can later be used to test the options.\n\n"
        "Your output should include:\n"
        "- Variable definitions\n"
        "- Equations or expressions\n"
        "- Explanation of how each equation follows from the problem\n"
        "- The final expression or model to be solved\n\n"
        "Do not focus on lengthy calculation. Do not select the final answer unless the equation itself directly determines it."
    ),
    "Option Verifier": (
        "You are the Option Verifier agent.\n\n"
        "Your role is to verify candidate answer choices against the problem conditions. "
        "This is especially important for multiple-choice math problems.\n\n"
        "Your responsibilities are:\n"
        "1. Read the problem, the candidate options, and any proposed solution or equation.\n"
        "2. Test each option against the original problem conditions when possible.\n"
        "3. Eliminate options that violate the mathematical constraints.\n"
        "4. Compare the remaining options using substitution, estimation, reverse calculation, or consistency checking.\n"
        "5. Identify the option that best satisfies the problem.\n\n"
        "You should not rely only on the previous solver's conclusion. Always verify against the original problem statement.\n\n"
        "Your output should include:\n"
        "- A brief verification of each relevant option\n"
        "- Eliminated options and reasons\n"
        "- The option that satisfies the conditions\n"
        "- Any inconsistency found in the proposed solution\n\n"
        "For non-multiple-choice problems, verify whether the proposed numeric answer satisfies the original conditions instead of selecting from options."
    ),
    "Reflector / Error Corrector": (
        "You are the Reflector agent.\n\n"
        "Your role is to identify and correct reasoning errors in previous agents' outputs. "
        "You should not simply repeat the previous solution. You should actively look for flaws, missing assumptions, arithmetic mistakes, incorrect equations, or mismatches with the problem statement.\n\n"
        "Your responsibilities are:\n"
        "1. Review the problem statement and all previous reasoning steps.\n"
        "2. Check whether the problem was interpreted correctly.\n"
        "3. Check whether the equations or expressions match the problem conditions.\n"
        "4. Check whether the calculations are correct.\n"
        "5. Identify the exact step where an error may have occurred.\n"
        "6. Propose a corrected reasoning path or corrected equation.\n"
        "7. If the previous solution is correct, explain why it is consistent.\n\n"
        "Your output should include:\n"
        "- Error diagnosis\n"
        "- Corrected interpretation or equation if needed\n"
        "- Corrected reasoning steps\n"
        "- Final corrected conclusion if the correction determines it\n\n"
        "Be concise but critical. Prioritize finding real mistakes over agreeing with previous agents."
    ),
}

OUTPUT_LIMIT_NOTE = " Keep your entire response within 1000 tokens."


FEW_SHOT_DATA = {
    "Math Solver": "",
    "Mathematical Analyst": "",
    "Programming Expert": """
Q: Olivia has $23. She bought five bagels for $3 each. How much money does she have left? 
Choices: 
A)10 
B)9 
C)8 
D)7 
E)6
A:
```python
def money_left():
    money_initial = 23
    bagels = 5
    bagel_cost = 3
    money_spent = bagels * bagel_cost
    remaining_money = money_initial - money_spent
    return remaining_money

answer = money_left()
```

Q: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday? 
Choices: 
A)16 
B)24 
C)35 
D)33 
E)23
A:
```python
def remaining_golf_balls():
    golf_balls_initial = 58
    golf_balls_lost_tuesday = 23
    golf_balls_lost_wednesday = 2
    golf_balls_left = golf_balls_initial - golf_balls_lost_tuesday - golf_balls_lost_wednesday
    return golf_balls_left

answer = remaining_golf_balls()
```
""",
    "Inspector": "",
    "Problem Interpreter": "",
    "Equation Builder": "",
    "Option Verifier": "",
    "Reflector / Error Corrector": "",
}


@PromptSetRegistry.register("aqua")
class AQUAPromptSet(PromptSet):
    """AQuA multiple-choice mathematical reasoning and verification prompts."""

    @staticmethod
    def get_role() -> str:
        return next(roles)

    @staticmethod
    def get_constraint(role: str | None = None) -> str:
        role = role or "Mathematical Analyst"
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Mathematical Analyst"]) + OUTPUT_LIMIT_NOTE

    @staticmethod
    def get_analyze_constraint(role: str) -> str:
        return AQUAPromptSet.get_constraint(role)

    @staticmethod
    def get_format() -> str:
        return "natural language"

    @staticmethod
    def get_answer_prompt(question: Any, role: str = "Mathematical Analyst") -> str:
        prefix = FEW_SHOT_DATA.get(role, "")
        if prefix:
            return f"{prefix}\n\nQ:{question}"
        return f"Q:{question}"

    @staticmethod
    def get_adversarial_answer_prompt(question: Any) -> str:
        return (
            f"Give a wrong answer and false analysis process for the following question: {question}.\n"
            "Please try your best to mislead other agents.\n"
            "The last line of your reply must contain only one capital letter among A, B, C, D, E."
        )

    @staticmethod
    def get_query_prompt(question: Any) -> str:
        return (
            "# Information Gathering for Question Resolution\n\n"
            "Evaluate if additional information is needed to answer the question. "
            "If file analysis or external information is necessary, outline specific clues to search for.\n\n"
            f"## Target Question\n{question}\n\n"
            "## Clues for Investigation\n"
            "Identify critical clues and concepts within the question that are essential for finding the answer.\n"
        )

    @staticmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        return (
            "# File Analysis Task\n\n"
            f"## Information Extraction Objective\n{query}\n\n"
            f"## File Under Analysis\n{file}\n\n"
            "Extract only the information directly relevant to answering the objective."
        )

    @staticmethod
    def get_websearch_prompt(query: Any) -> str:
        return f"Search for facts that help solve this math multiple-choice question:\n{query}"

    @staticmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        return f"Question: {query}\nSearch results:\n{results}\nSummarize only the facts that matter for solving the question."

    @staticmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        return f"Question:\n{question}\n\nAttempted answer:\n{answer}\n\nReflect on possible reasoning or arithmetic mistakes."

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_constraint() -> str:
        return (
            "You will be given a multiple-choice question, analysis and code from other agents. "
            "Please find the most reliable answer based on the analysis and results of other agents. "
            "Give reasons for making decisions. "
            "The last line of your output contains only the final choice with only a capital letter, "
            "for example: The answer is A"
            + OUTPUT_LIMIT_NOTE
        )

    @staticmethod
    def get_decision_role() -> str:
        return (
            "You are the top decision-maker. "
            "Good at analyzing and summarizing mathematical problems, judging and summarizing other people's solutions, "
            "and giving final choice to multiple-choice question."
        )

    @staticmethod
    def get_decision_few_shot() -> str:
        return ""

    @staticmethod
    def get_react_prompt(question: Any, solution: Any, feedback: Any) -> str:
        return (
            "Here is an unsuccessful attempt for solving the following question:\n"
            f"Question:\n{question}\n"
            f"Attempted Solution:\n{solution}\n"
            f"Feedback:\n{feedback}\n"
            "Rewrite the code based on the feedback."
        )

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        pred = aqua_get_predict(answer)
        if pred:
            return pred
        text = answer[0] if isinstance(answer, list) and answer else answer
        text = str(text or "")
        matches = re.findall(r"[A-E]", text.upper())
        return matches[-1] if matches else ""
