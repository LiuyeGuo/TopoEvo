"""Multiple-choice agent that eliminates incorrect options."""
from typing import Any, Dict, List

from topoevo.graph.node import Node
from topoevo.agents.agent_registry import AgentRegistry
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.prompt.prompt_set_registry import PromptSetRegistry


@AgentRegistry.register("OptionEliminator")
class OptionEliminator(Node):
    """Option-elimination analyst for MMLU tasks."""

    def __init__(
        self,
        id: str | None = None,
        role: str = None,
        domain: str = "",
        llm_name: str = "",
        prompt_hint: str = "",
    ):
        super().__init__(id, "OptionEliminator", domain, llm_name, prompt_hint=prompt_hint)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = role or "Option Eliminator"

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ) -> List[Any]:
        system_prompt = (
            "You are an expert at multiple-choice elimination. "
            "Your job is to rule out wrong options one by one, compare remaining candidates, "
            "and end with the single most likely answer. "
            "Do not rely on vague intuition; explicitly state why options are rejected."
        )
        system_prompt = self.apply_prompt_hint(system_prompt)
        user_prompt = f"The task is:\n{raw_inputs['task']}\n"
        if spatial_info:
            refs = []
            for agent_id, info in spatial_info.items():
                refs.append(f"Agent {agent_id}, role={info['role']}, output={info['output']}")
            user_prompt += "\nOther agent analyses:\n" + "\n".join(refs)
        if temporal_info:
            refs = []
            for agent_id, info in temporal_info.items():
                refs.append(f"Previous round agent {agent_id}, role={info['role']}, output={info['output']}")
            user_prompt += "\nPrevious round analyses:\n" + "\n".join(refs)
        user_prompt += (
            "\nPlease eliminate incorrect options explicitly and finish with the final letter choice on the first line."
        )
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs
    ):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)
