"""Code-writing agent for programming tasks and programmatic MMLU reasoning."""
from typing import Any, Dict, List

from topoevo.graph.node import Node
from topoevo.agents.agent_registry import AgentRegistry
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.prompt.prompt_set_registry import PromptSetRegistry


@AgentRegistry.register("CodeWriting")
class CodeWriting(Node):
    """Write code for programming tasks or perform structured programmatic reasoning."""

    def __init__(
        self,
        id: str | None = None,
        role: str = None,
        domain: str = "",
        llm_name: str = "",
        prompt_hint: str = "",
    ):
        """Bind the model, prompt set, and current role."""
        super().__init__(id, "CodeWriting", domain, llm_name, prompt_hint=prompt_hint)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        try:
            self.constraint = self.apply_prompt_hint(self.prompt_set.get_constraint(self.role))
        except TypeError:
            self.constraint = self.apply_prompt_hint(self.prompt_set.get_constraint())

    def _process_inputs(
        self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs
    ) -> List[Any]:
        """Build domain-specific prompts with optional internal-test feedback."""
        if self.domain == "mmlu":
            return self._process_mmlu_inputs(raw_inputs, spatial_info, temporal_info)
        from topoevo.tools.coding.python_executor import PyExecutor

        system_prompt = self.constraint
        spatial_str = ""
        temporal_str = ""
        for agent_id, info in spatial_info.items():
            if (
                info["output"].startswith("```python")
                and info["output"].endswith("```")
                and self.role not in ("Normal Programmer", "Stupid Programmer")
            ):
                output = info["output"].lstrip("```python\n").rstrip("\n```")
                is_solved, feedback, _ = PyExecutor().execute(output, self.internal_tests, timeout=10)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                spatial_str += (
                    f"Agent {agent_id} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                spatial_str += f"Agent {agent_id} as a {info['role']} provides the following info: {info['output']}\n\n"
        for agent_id, info in temporal_info.items():
            if (
                info["output"].startswith("```python")
                and info["output"].endswith("```")
                and self.role not in ("Normal Programmer", "Stupid Programmer")
            ):
                output = info["output"].lstrip("```python\n").rstrip("\n```")
                is_solved, feedback, _ = PyExecutor().execute(output, self.internal_tests, timeout=10)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                temporal_str += (
                    f"Agent {agent_id} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                temporal_str += f"Agent {agent_id} as a {info['role']} provides the following info: {info['output']}\n\n"
        user_prompt = f"The task is:\n\n{raw_inputs['task']}\n"
        if spatial_str:
            user_prompt += f"At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        if temporal_str:
            user_prompt += f"In the last round of dialogue, the outputs and feedbacks of some agents were:\n\n{temporal_str}"
        return system_prompt, user_prompt

    def _process_mmlu_inputs(
        self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict]
    ) -> List[Any]:
        """Use programmatic reasoning rather than code generation for MMLU."""
        system_prompt = (
            "You are a programmatic reasoning agent for multiple-choice problems. "
            "Do not write code. Instead, reason as if you were designing a small algorithm: "
            "extract constraints, enumerate candidate options, eliminate impossible cases, "
            "and organize the final choice systematically."
        )
        system_prompt = self.apply_prompt_hint(system_prompt)
        spatial_str = ""
        temporal_str = ""
        for agent_id, info in spatial_info.items():
            spatial_str += f"Agent {agent_id} as a {info['role']} provides the following info: {info['output']}\n\n"
        for agent_id, info in temporal_info.items():
            temporal_str += f"Agent {agent_id} as a {info['role']} provides the following info: {info['output']}\n\n"
        user_prompt = (
            f"The task is:\n\n{raw_inputs['task']}\n\n"
            "Please solve it with programmatic reasoning: break the problem into constraints, "
            "compare answer options systematically, and state the final letter on the first line."
        )
        if spatial_str:
            user_prompt += f"\n\nOther agent outputs:\n\n{spatial_str}"
        if temporal_str:
            user_prompt += f"\n\nPrevious round outputs:\n\n{temporal_str}"
        return system_prompt, user_prompt

    def extract_example(self, prompt: str) -> list:
        """Convert doctest-style examples into assertion tests."""
        prompt = prompt["task"]
        lines = (line.strip() for line in prompt.split("\n") if line.strip())
        results = []
        lines_iter = iter(lines)
        for line in lines_iter:
            if line.startswith(">>>"):
                function_call = line[4:]
                expected_output = next(lines_iter, None)
                if expected_output:
                    results.append(f"assert {function_call} == {expected_output}")
        return results

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        """Generate code or programmatic reasoning synchronously."""
        self.internal_tests = self.extract_example(input)
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs
    ):
        """Generate asynchronously or reuse neighboring code that passed tests."""
        self.internal_tests = self.extract_example(input)
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        if system_prompt == "is_solved":
            return user_prompt
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)
