"""Mathematical solver that can aggregate neighboring numeric predictions."""
from typing import List, Any, Dict

from topoevo.graph.node import Node
from topoevo.agents.agent_registry import AgentRegistry
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.prompt.prompt_set_registry import PromptSetRegistry
from topoevo.tools.coding.python_executor import execute_code_get_return
from topoevo.datasets.gsm8k_dataset import gsm_get_predict

@AgentRegistry.register('MathSolver')
class MathSolver(Node):
    """Build role-specific math prompts and optionally evaluate generated code."""

    def __init__(
        self,
        id: str | None =None,
        role:str = None,
        domain: str = "",
        llm_name: str = "",
        prompt_hint: str = "",
    ):
        """Bind the model and domain prompt set."""
        super().__init__(id, "MathSolver" ,domain, llm_name, prompt_hint=prompt_hint)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.apply_prompt_hint(self.prompt_set.get_constraint(self.role))
        
    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Dict], temporal_info:Dict[str,Dict], **kwargs)->List[Any]:
        """Build prompts and aggregate numeric hints for the Math Solver role."""
        system_prompt = self.constraint
        spatial_str = ""
        temporal_str = ""
        user_prompt = self.prompt_set.get_answer_prompt(question=raw_inputs["task"],role=self.role)
        if self.role == "Math Solver":
            user_prompt += "(Hint: The answer is near to"
            for id, info in spatial_info.items():
                # if 'None.' in (info['output'] if isinstance(info['output'], list) else [info['output']]):
                #     print(info['output'])
                #     print(66666666)
                    # continue
                user_prompt += " "+gsm_get_predict(info["output"])
            for id, info in temporal_info.items():
                # if 'None.' in (info['output'] if isinstance(info['output'], list) else [info['output']]):
                #     print(info['output'])
                #     print(66666666)
                    # continue
                user_prompt += " "+gsm_get_predict(info["output"])
            user_prompt += ")."
        else:
            for id, info in spatial_info.items():
                # if 'None.' in (info['output'] if isinstance(info['output'], list) else [info['output']]):
                #     print(info['output'])
                #     print(66666666)
                    # continue
                spatial_str += f"Agent {id} as a {info['role']} his answer to this question is:\n\n{info['output']}\n\n"
            for id, info in temporal_info.items():
                # if 'None.' in (info['output'] if isinstance(info['output'], list) else [info['output']]):
                #     print(info['output'])
                #     print(66666666)
                    # continue
                temporal_str += f"Agent {id} as a {info['role']} his answer to this question was:\n\n{info['output']}\n\n"
            user_prompt += f"At the same time, there are the following responses to the same question for your reference:\n\n{spatial_str} \n\n" if len(spatial_str) else ""
            user_prompt += f"In the last round of dialogue, there were the following responses to the same question for your reference: \n\n{temporal_str}" if len(temporal_str) else ""
        return system_prompt, user_prompt
    
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """Solve synchronously with the LLM."""
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        response = self.llm.gen(message)
        return response

    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """Solve asynchronously and evaluate code for the Programming Expert role."""
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        response = await self.llm.agen(message)
        if self.role == "Programming Expert":
            answer = execute_code_get_return(response.lstrip("```python\n").rstrip("\n```"))
            response += f"\nthe answer is {answer}"
        return response
