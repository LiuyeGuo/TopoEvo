"""Agent-pool specifications, containers, and default task pools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class AgentSpec:
    """Describe an agent entry referenced by genotypes through ``entry_id``."""

    entry_id: str
    registry_name: str
    default_role: Optional[str] = None
    role_description: str = ""
    domain_specialty: str = "general"
    tool_access: List[str] = field(default_factory=list)
    mutation_space: Dict[str, Any] = field(default_factory=dict)

    def node_kwargs(self) -> Dict[str, Any]:
        """Build initial keyword arguments for the agent registry."""
        kw: Dict[str, Any] = {}
        if self.default_role is not None:
            kw["role"] = self.default_role
        return kw


class AgentPool:
    """Read-only collection of agent specifications indexed by entry ID."""

    def __init__(self, entries: Sequence[AgentSpec], evolvable_entry_ids: Optional[Sequence[str]] = None) -> None:
        self._by_id: Dict[str, AgentSpec] = {e.entry_id: e for e in entries}
        if evolvable_entry_ids is None:
            evolvable_entry_ids = [e.entry_id for e in entries]
        self._evolvable_ids: List[str] = [eid for eid in evolvable_entry_ids if eid in self._by_id]

    def get(self, entry_id: str) -> AgentSpec:
        """Return an agent specification by entry ID."""
        return self._by_id[entry_id]

    def ids(self) -> List[str]:
        """List entry IDs available for sampling and evolution."""
        return list(self._evolvable_ids)

    def all_ids(self) -> List[str]:
        """List all entry IDs, including hidden fixed nodes."""
        return list(self._by_id.keys())

    def all_specs(self) -> List[AgentSpec]:
        """Return all agent specifications in the pool."""
        return list(self._by_id.values())


MMLU_ENTRIES = [
    AgentSpec(
        entry_id="mmlu_ke",
        registry_name="AnalyzeAgent",
        default_role="Knowlegable Expert",
        role_description="Knowledgeable expert, wiki entities",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Critic", "Mathematician"]},
    ),
    AgentSpec(
        entry_id="mmlu_critic",
        registry_name="AnalyzeAgent",
        default_role="Critic",
        role_description="Critic",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Knowlegable Expert", "Psychologist"]},
    ),
    AgentSpec(
        entry_id="mmlu_math",
        registry_name="AnalyzeAgent",
        default_role="Mathematician",
        role_description="Mathematician",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Knowlegable Expert", "Programmer"]},
    ),
    AgentSpec(
        entry_id="mmlu_psy",
        registry_name="AnalyzeAgent",
        default_role="Psychologist",
        role_description="Psychologist",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Historian", "Doctor"]},
    ),
    AgentSpec(
        entry_id="mmlu_hist",
        registry_name="AnalyzeAgent",
        default_role="Historian",
        role_description="Historian",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Lawyer", "Economist"]},
    ),
    AgentSpec(
        entry_id="mmlu_coder",
        registry_name="CodeWriting",
        default_role="Programmer",
        role_description="Programmatic reasoning agent",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Programmer", "Mathematician"]},
    ),
    AgentSpec(
        entry_id="mmlu_elim",
        registry_name="OptionEliminator",
        default_role="Option Eliminator",
        role_description="Eliminates wrong options systematically",
        domain_specialty="mmlu",
        mutation_space={"alt_roles": ["Option Eliminator", "Critic"]},
    ),
]


AQUA_FIXED_ENTRY_ID = "aqua_problem_interpreter_fixed"
SVAMP_FIXED_ENTRY_ID = "svamp_problem_interpreter_fixed"
GSM8K_FIXED_ENTRY_ID = "gsm8k_problem_interpreter_fixed"
MAWPS_FIXED_ENTRY_ID = "mawps_problem_interpreter_fixed"
HUMANEVAL_FIXED_ENTRY_ID = "humaneval_problem_interpreter_fixed"


AQUA_ENTRIES = [
    AgentSpec(
        entry_id=AQUA_FIXED_ENTRY_ID,
        registry_name="AnalyzeAgent",
        default_role="Problem Interpreter",
        role_description="Fixed problem interpreter for AQuA",
        domain_specialty="aqua",
    ),
    AgentSpec(
        entry_id="aqua_math_solver",
        registry_name="MathSolver_aqua",
        default_role="Math Solver",
        role_description="Primary math solver with hint aggregation",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="aqua_math_analyst",
        registry_name="MathSolver_aqua",
        default_role="Mathematical Analyst",
        role_description="Mathematical analyst",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Math Solver", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="aqua_programming_expert",
        registry_name="MathSolver_aqua",
        default_role="Programming Expert",
        role_description="Programming expert for computational solving",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="aqua_inspector",
        registry_name="MathSolver_aqua",
        default_role="Inspector",
        role_description="Inspector for solution checking",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Reflector / Error Corrector", "Option Verifier"]},
    ),
    AgentSpec(
        entry_id="aqua_equation_builder",
        registry_name="AnalyzeAgent",
        default_role="Equation Builder",
        role_description="Builds equations from interpreted problems",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Problem Interpreter"]},
    ),
    AgentSpec(
        entry_id="aqua_option_verifier",
        registry_name="AnalyzeAgent",
        default_role="Option Verifier",
        role_description="Verifies multiple-choice options",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Inspector", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="aqua_reflector",
        registry_name="AnalyzeAgent",
        default_role="Reflector / Error Corrector",
        role_description="Finds and corrects reasoning errors",
        domain_specialty="aqua",
        mutation_space={"alt_roles": ["Inspector", "Equation Builder"]},
    ),
]


SVAMP_ENTRIES = [
    AgentSpec(
        entry_id=SVAMP_FIXED_ENTRY_ID,
        registry_name="AnalyzeAgent",
        default_role="Problem Interpreter",
        role_description="Fixed problem interpreter for SVAMP",
        domain_specialty="svamp",
    ),
    AgentSpec(
        entry_id="svamp_math_solver",
        registry_name="MathSolver_svamp",
        default_role="Math Solver",
        role_description="Primary numeric word-problem solver",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="svamp_math_analyst",
        registry_name="MathSolver_svamp",
        default_role="Mathematical Analyst",
        role_description="Mathematical analyst for arithmetic relations",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Math Solver", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="svamp_programming_expert",
        registry_name="MathSolver_svamp",
        default_role="Programming Expert",
        role_description="Programming expert for numeric computation",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="svamp_inspector",
        registry_name="MathSolver_svamp",
        default_role="Inspector",
        role_description="Inspector for interpretation and arithmetic checking",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Reflector / Error Corrector", "Numeric Verifier"]},
    ),
    AgentSpec(
        entry_id="svamp_equation_builder",
        registry_name="AnalyzeAgent",
        default_role="Equation Builder",
        role_description="Builds arithmetic expressions from interpreted problems",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Problem Interpreter"]},
    ),
    AgentSpec(
        entry_id="svamp_numeric_verifier",
        registry_name="AnalyzeAgent",
        default_role="Numeric Verifier",
        role_description="Verifies numeric answers against the word problem",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Inspector", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="svamp_reflector",
        registry_name="AnalyzeAgent",
        default_role="Reflector / Error Corrector",
        role_description="Finds and corrects numeric reasoning errors",
        domain_specialty="svamp",
        mutation_space={"alt_roles": ["Inspector", "Equation Builder"]},
    ),
]


GSM8K_ENTRIES = [
    AgentSpec(
        entry_id=GSM8K_FIXED_ENTRY_ID,
        registry_name="AnalyzeAgent",
        default_role="Problem Interpreter",
        role_description="Fixed problem interpreter for GSM8K",
        domain_specialty="gsm8k",
    ),
    AgentSpec(
        entry_id="gsm8k_math_solver",
        registry_name="MathSolver_svamp",
        default_role="Math Solver",
        role_description="Primary GSM8K numeric word-problem solver",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="gsm8k_math_analyst",
        registry_name="MathSolver_svamp",
        default_role="Mathematical Analyst",
        role_description="Mathematical analyst for GSM8K arithmetic relations",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Math Solver", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="gsm8k_programming_expert",
        registry_name="MathSolver_svamp",
        default_role="Programming Expert",
        role_description="Programming expert for GSM8K numeric computation",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="gsm8k_inspector",
        registry_name="MathSolver_svamp",
        default_role="Inspector",
        role_description="Inspector for GSM8K interpretation and arithmetic checking",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Reflector / Error Corrector", "Numeric Verifier"]},
    ),
    AgentSpec(
        entry_id="gsm8k_equation_builder",
        registry_name="AnalyzeAgent",
        default_role="Equation Builder",
        role_description="Builds arithmetic expressions from GSM8K word problems",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Problem Interpreter"]},
    ),
    AgentSpec(
        entry_id="gsm8k_numeric_verifier",
        registry_name="AnalyzeAgent",
        default_role="Numeric Verifier",
        role_description="Verifies numeric answers for GSM8K",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Inspector", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="gsm8k_reflector",
        registry_name="AnalyzeAgent",
        default_role="Reflector / Error Corrector",
        role_description="Finds and corrects GSM8K numeric reasoning errors",
        domain_specialty="gsm8k",
        mutation_space={"alt_roles": ["Inspector", "Equation Builder"]},
    ),
]


MAWPS_ENTRIES = [
    AgentSpec(
        entry_id=MAWPS_FIXED_ENTRY_ID,
        registry_name="AnalyzeAgent",
        default_role="Problem Interpreter",
        role_description="Fixed problem interpreter for MAWPS",
        domain_specialty="mawps",
    ),
    AgentSpec(
        entry_id="mawps_math_solver",
        registry_name="MathSolver_svamp",
        default_role="Math Solver",
        role_description="Primary MAWPS numeric word-problem solver",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="mawps_math_analyst",
        registry_name="MathSolver_svamp",
        default_role="Mathematical Analyst",
        role_description="Mathematical analyst for MAWPS arithmetic relations",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Math Solver", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="mawps_programming_expert",
        registry_name="MathSolver_svamp",
        default_role="Programming Expert",
        role_description="Programming expert for MAWPS numeric computation",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Inspector"]},
    ),
    AgentSpec(
        entry_id="mawps_inspector",
        registry_name="MathSolver_svamp",
        default_role="Inspector",
        role_description="Inspector for MAWPS interpretation and arithmetic checking",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Reflector / Error Corrector", "Numeric Verifier"]},
    ),
    AgentSpec(
        entry_id="mawps_equation_builder",
        registry_name="AnalyzeAgent",
        default_role="Equation Builder",
        role_description="Builds arithmetic expressions from MAWPS word problems",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Mathematical Analyst", "Problem Interpreter"]},
    ),
    AgentSpec(
        entry_id="mawps_numeric_verifier",
        registry_name="AnalyzeAgent",
        default_role="Numeric Verifier",
        role_description="Verifies numeric answers for MAWPS",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Inspector", "Reflector / Error Corrector"]},
    ),
    AgentSpec(
        entry_id="mawps_reflector",
        registry_name="AnalyzeAgent",
        default_role="Reflector / Error Corrector",
        role_description="Finds and corrects MAWPS numeric reasoning errors",
        domain_specialty="mawps",
        mutation_space={"alt_roles": ["Inspector", "Equation Builder"]},
    ),
]


HUMANEVAL_ENTRIES = [
    AgentSpec(
        entry_id=HUMANEVAL_FIXED_ENTRY_ID,
        registry_name="AnalyzeAgent",
        default_role="Project Manager",
        role_description="Fixed first analysis node for HumanEval",
        domain_specialty="humaneval",
    ),
    AgentSpec(
        entry_id="humaneval_project_manager",
        registry_name="CodeWriting",
        default_role="Project Manager",
        role_description="High-level code structure planner",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Algorithm Designer", "Code Reviewer"]},
    ),
    AgentSpec(
        entry_id="humaneval_algorithm_designer",
        registry_name="CodeWriting",
        default_role="Algorithm Designer",
        role_description="Algorithm designer for implementation planning",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Project Manager", "Edge Case Analyst"]},
    ),
    AgentSpec(
        entry_id="humaneval_programming_expert",
        registry_name="CodeWriting",
        default_role="Programming Expert",
        role_description="Primary implementation writer",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Bug Fixer", "Code Reviewer"]},
    ),
    AgentSpec(
        entry_id="humaneval_test_analyst",
        registry_name="CodeWriting",
        default_role="Test Analyst",
        role_description="Analyzes tests and failure signals",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Edge Case Analyst", "Code Reviewer"]},
    ),
    AgentSpec(
        entry_id="humaneval_bug_fixer",
        registry_name="CodeWriting",
        default_role="Bug Fixer",
        role_description="Repairs incorrect or incomplete code",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Programming Expert", "Code Reviewer"]},
    ),
    AgentSpec(
        entry_id="humaneval_code_reviewer",
        registry_name="CodeWriting",
        default_role="Code Reviewer",
        role_description="Reviews correctness and hidden-test robustness",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Test Analyst", "Edge Case Analyst"]},
    ),
    AgentSpec(
        entry_id="humaneval_edge_case_analyst",
        registry_name="CodeWriting",
        default_role="Edge Case Analyst",
        role_description="Designs compact hidden-test-oriented edge cases",
        domain_specialty="humaneval",
        tool_access=["code_executor"],
        mutation_space={"alt_roles": ["Test Analyst", "Algorithm Designer"]},
    ),
]


def default_mmlu_pool() -> AgentPool:
    """Return the default seven-entry MMLU agent pool."""
    return AgentPool(MMLU_ENTRIES)


def default_aqua_pool() -> AgentPool:
    """Return the AQuA pool; the fixed interpreter is excluded from evolution."""
    evolvable = [entry.entry_id for entry in AQUA_ENTRIES if entry.entry_id != AQUA_FIXED_ENTRY_ID]
    return AgentPool(AQUA_ENTRIES, evolvable_entry_ids=evolvable)


def default_svamp_pool() -> AgentPool:
    """Return the SVAMP pool; the fixed interpreter is excluded from evolution."""
    evolvable = [entry.entry_id for entry in SVAMP_ENTRIES if entry.entry_id != SVAMP_FIXED_ENTRY_ID]
    return AgentPool(SVAMP_ENTRIES, evolvable_entry_ids=evolvable)


def default_gsm8k_pool() -> AgentPool:
    """Return the GSM8K pool; the fixed interpreter is excluded from evolution."""
    evolvable = [entry.entry_id for entry in GSM8K_ENTRIES if entry.entry_id != GSM8K_FIXED_ENTRY_ID]
    return AgentPool(GSM8K_ENTRIES, evolvable_entry_ids=evolvable)


def default_mawps_pool() -> AgentPool:
    """Return the MAWPS pool; the fixed interpreter is excluded from evolution."""
    evolvable = [entry.entry_id for entry in MAWPS_ENTRIES if entry.entry_id != MAWPS_FIXED_ENTRY_ID]
    return AgentPool(MAWPS_ENTRIES, evolvable_entry_ids=evolvable)


def default_humaneval_pool() -> AgentPool:
    """Return the HumanEval agent pool."""
    evolvable = [entry.entry_id for entry in HUMANEVAL_ENTRIES if entry.entry_id != HUMANEVAL_FIXED_ENTRY_ID]
    return AgentPool(HUMANEVAL_ENTRIES, evolvable_entry_ids=evolvable)


__all__ = [
    "AgentSpec",
    "AgentPool",
    "MMLU_ENTRIES",
    "AQUA_ENTRIES",
    "SVAMP_ENTRIES",
    "GSM8K_ENTRIES",
    "MAWPS_ENTRIES",
    "HUMANEVAL_ENTRIES",
    "AQUA_FIXED_ENTRY_ID",
    "SVAMP_FIXED_ENTRY_ID",
    "GSM8K_FIXED_ENTRY_ID",
    "MAWPS_FIXED_ENTRY_ID",
    "HUMANEVAL_FIXED_ENTRY_ID",
    "default_mmlu_pool",
    "default_aqua_pool",
    "default_svamp_pool",
    "default_gsm8k_pool",
    "default_mawps_pool",
    "default_humaneval_pool",
]
