"""SVAMP math solver agent with numeric hint aggregation."""
from __future__ import annotations

from typing import Any, Dict, List

from topoevo.datasets.svamp_dataset import svamp_get_predict

from topoevo.agents.agent_registry import AgentRegistry
from topoevo.graph.node import Node
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.prompt.prompt_set_registry import PromptSetRegistry
from topoevo.tools.coding.python_executor import execute_code_get_return


@AgentRegistry.register("MathSolver_svamp")
class MathSolverSVAMP(Node):
    """Math role agent for open numeric SVAMP word problems."""

    def __init__(
        self,
        id: str | None = None,
        role: str = None,
        domain: str = "",
        llm_name: str = "",
        prompt_hint: str = "",
    ):
        super().__init__(id, "MathSolver_svamp", domain, llm_name, prompt_hint=prompt_hint)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.apply_prompt_hint(self.prompt_set.get_constraint(self.role))

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ) -> List[Any]:
        system_prompt = self.constraint
        user_prompt = self.prompt_set.get_answer_prompt(question=raw_inputs["task"], role=self.role)
        if self.role == "Math Solver":
            hints = []
            for info in list(spatial_info.values()) + list(temporal_info.values()):
                pred = svamp_get_predict(info["output"])
                if pred:
                    hints.append(pred)
            if hints:
                user_prompt += "\nNumeric hints from other agents: " + ", ".join(hints) + "."
            return system_prompt, user_prompt

        spatial_str = ""
        temporal_str = ""
        for agent_id, info in spatial_info.items():
            spatial_str += f"Agent {agent_id} as a {info['role']} answered:\n\n{info['output']}\n\n"
        for agent_id, info in temporal_info.items():
            temporal_str += f"Agent {agent_id} as a {info['role']} previously answered:\n\n{info['output']}\n\n"
        if spatial_str:
            user_prompt += f"\nOther agents' current outputs:\n\n{spatial_str}"
        if temporal_str:
            user_prompt += f"\nPrevious round outputs:\n\n{temporal_str}"
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = await self.llm.agen(message)
        if self.role == "Programming Expert":
            answer = execute_code_get_return(str(response).lstrip("```python\n").rstrip("\n```"))
            response += f"\nThe answer is {answer}"
        return response
