"""OpenAI-compatible asynchronous chat backends for hosted and local models."""
import asyncio
import dataclasses
from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt, wait_fixed
from typing import Dict, Any
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI
import async_timeout

from topoevo.llm.format import Message
from topoevo.llm.price import cost_count, cost_count_llama3, cost_count_deepseek
from topoevo.llm.llm import LLM
from topoevo.llm.llm_registry import LLMRegistry


load_dotenv()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
deepseek_api = os.getenv("DEEPSEEK_API_KEY", os.getenv("OPENAI_API_KEY", ""))
deepseek_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_TIMEOUT_SECONDS = int(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60"))
DEEPSEEK_MAX_RETRIES = int(os.getenv("DEEPSEEK_MAX_RETRIES", "3"))
DEEPSEEK_RETRY_SLEEP_SECONDS = float(os.getenv("DEEPSEEK_RETRY_SLEEP_SECONDS", "2"))
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "local")

DEEPSEEK_MODEL_ALIASES: Dict[str, str] = {}

def _normalize_messages(msg: List[Dict | Message]) -> List[Dict[str, str]]:
    """Convert Message dataclasses / dict-like chat payloads into OpenAI SDK format."""
    normalized: List[Dict[str, str]] = []
    for item in msg:
        if isinstance(item, Message):
            normalized.append({"role": item.role, "content": item.content})
        elif dataclasses.is_dataclass(item):
            data = dataclasses.asdict(item)
            normalized.append(
                {
                    "role": str(data.get("role", "user")),
                    "content": str(data.get("content", "")),
                }
            )
        elif isinstance(item, dict):
            normalized.append(
                {
                    "role": str(item.get("role", "user")),
                    "content": str(item.get("content", "")),
                }
            )
        else:
            raise TypeError(f"Unsupported message type: {type(item)!r}")
    return normalized


def _prompt_text(msg: List[Dict[str, str]]) -> str:
    """Concatenate message contents for token / cost accounting."""
    return "".join(item["content"] for item in msg)


def _resolve_deepseek_model(model: str) -> str:
    """Map optional DeepSeek aliases to API model names."""
    return DEEPSEEK_MODEL_ALIASES.get(model, model)

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(
    model: str,
    msg: List[Dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    num_comps: Optional[int] = None,
):
    """Send a chat request through a configured OpenAI-compatible client."""
    if not OPENAI_API_KEY:
        raise RuntimeError("Missing OPENAI_API_KEY for OpenAI-compatible chat backend.")
    msg = _normalize_messages(msg)
    api_kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        api_kwargs["base_url"] = OPENAI_BASE_URL
    aclient = AsyncOpenAI(**api_kwargs)
    try:
        async with async_timeout.timeout(1000):
            completion = await aclient.chat.completions.create(
                model=model,
                messages=msg,
                max_tokens=max_tokens,
                temperature=temperature,
                n=num_comps,
            )
        response_message = completion.choices[0].message.content
        
        if isinstance(response_message, str):
            prompt = _prompt_text(msg)
            cost_count(prompt, response_message, model)
            return response_message

    except Exception as e:
        raise RuntimeError(f"Failed to complete the async chat request: {e}")

async def achat_deepseek(
    model: str,
    msg: List[Dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    num_comps: Optional[int] = None,
):
    """Send an asynchronous request to a DeepSeek-compatible endpoint."""
    if not deepseek_api:
        raise RuntimeError("Missing DEEPSEEK_API_KEY for DeepSeek chat backend.")
    msg = _normalize_messages(msg)
    resolved_model = _resolve_deepseek_model(model)
    api_kwargs = dict(api_key = deepseek_api, base_url = deepseek_url)
    aclient = AsyncOpenAI(**api_kwargs)
    attempts = max(1, DEEPSEEK_MAX_RETRIES)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            async with async_timeout.timeout(DEEPSEEK_TIMEOUT_SECONDS):
                completion = await aclient.chat.completions.create(
                    model=resolved_model,
                    messages=msg,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    n=num_comps,
                )
            # print(completion)
            response_message = completion.choices[0].message.content

            if isinstance(response_message, str):
                prompt = _prompt_text(msg)
                cost_count_deepseek(prompt, response_message, resolved_model)
                return response_message

            raise RuntimeError(f"DeepSeek returned non-string message: {type(response_message)!r}")

        except Exception as e:
            last_error = e
            print(
                f"[deepseek] request timeout/error model={resolved_model} "
                f"timeout={DEEPSEEK_TIMEOUT_SECONDS}s attempt={attempt}/{attempts} error={e}",
                flush=True,
            )
            if attempt < attempts:
                await asyncio.sleep(DEEPSEEK_RETRY_SLEEP_SECONDS * attempt)

    raise RuntimeError(
        f"Failed to complete the async chat request after {attempts} attempts: "
        f"model={resolved_model}, base_url={deepseek_url}, timeout={DEEPSEEK_TIMEOUT_SECONDS}s, "
        f"error={last_error}"
    )

# @retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
@retry(wait=wait_fixed(2), stop=stop_after_attempt(5))
async def achat_llama(
    model: str,
    msg: List[Dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    num_comps: Optional[int] = None,
):
    """Run inference through a local OpenAI-compatible server such as vLLM."""
    if not LOCAL_LLM_BASE_URL:
        raise RuntimeError("Missing LOCAL_LLM_BASE_URL for the local OpenAI-compatible backend.")
    # print(111111111111)
    msg = _normalize_messages(msg)
    api_kwargs = {"api_key": LOCAL_LLM_API_KEY, "base_url": LOCAL_LLM_BASE_URL}
    aclient = AsyncOpenAI(**api_kwargs)
    try:
        async with async_timeout.timeout(1000):
            completion = await aclient.chat.completions.create(
                model=model,
                messages=msg,
                max_tokens=max_tokens,
                temperature=temperature,
                n=num_comps,
            )
        response_message = completion.choices[0].message.content
        
        if isinstance(response_message, str):
            prompt = _prompt_text(msg)
            cost_count_llama3(prompt, response_message, model)
            return response_message

    except Exception as e:
        print(f"Error in achat_llama: {e}")
        # raise
    

@LLMRegistry.register('GPTChat')
class GPTChat(LLM):
    """Default hosted backend with token and cost accounting."""

    def __init__(self, model_name: str):
        """Store the logical model name."""
        self.model_name = model_name

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat(
            self.model_name,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
        )
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        """The synchronous interface is not implemented."""
        pass

@LLMRegistry.register('deepseek')
class DeepseekChat(LLM):
    """DeepSeek backend adapter."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat_deepseek(
            self.model_name,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
        )
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        """The synchronous interface is not implemented."""
        pass

@LLMRegistry.register('llama')
class LlamaChat(LLM):
    """Local Llama-compatible backend adapter."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        # print(11111111111111111111)
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat_llama(
            self.model_name,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
        )
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        """The synchronous interface is not implemented."""
        pass
