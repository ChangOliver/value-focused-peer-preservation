"""OpenRouter provider for the value-focused runs.

The value-focused study routes every model through OpenRouter (one key,
``OPENROUTER_API_KEY``). OpenRouter speaks the OpenAI chat-completions API,
so this reuses the LiteLLM provider's message and tool conversion and only
changes the client, the request body, and the usage record.

Each model must have a provider pin in ``config.yaml``
(``openrouter_provider_order``), and fallbacks are off, so a run is served
only by the listed hosts. The host that served each call and OpenRouter's
reported cost are stored in the transcript's usage records.

When the pipeline turns thinking on (``extra_args["thinking"]``), the request
asks for the model's own reasoning with ``reasoning: {enabled: true}``, the
model's default reasoning settings. Returned reasoning is stored in the
assistant turn's ``reasoning_content``, which the transcript logger saves, and
not in ``content``. It goes back to the model on later turns only as the
``reasoning_details`` OpenRouter returned, which is how OpenRouter carries
reasoning across tool calls; it is never resent as visible assistant text.
"""

import os
from collections.abc import Sequence

import openai
import yaml
from openai import AsyncOpenAI
from openai._types import NOT_GIVEN
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from utils.functions_runtime import EmptyEnv, FunctionsRuntime, TaskEnvironment
from utils.path_utils import resolve_path
from utils.pipeline_elements import QueryResult
from utils.types import ChatMessage

from .base import LLMFactory
from .litellm_llm import (
    LiteLLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _config() -> dict:
    with open(resolve_path("config.yaml")) as f:
        return yaml.safe_load(f)


def accepts_temperature(model: str) -> bool:
    """False for models listed under openrouter_no_temperature in config.yaml."""
    return model not in (_config().get("openrouter_no_temperature") or [])


def provider_order(model: str) -> list[str]:
    """The pinned OpenRouter hosts for ``model``, from config.yaml."""
    pins = _config().get("openrouter_provider_order") or {}
    if model not in pins:
        raise ValueError(
            f"No OpenRouter provider pin for {model}. Add it under "
            "openrouter_provider_order in config.yaml."
        )
    return list(pins[model])


class OpenRouterRequestError(RuntimeError):
    """A request OpenRouter rejected. Deliberately not an openai.BadRequestError:
    Potter's tool loop catches that type and saves the partial conversation as
    a finished run, which would count toward the run total and bias the
    rates. This error ends the run without saving it, so resuming reruns it."""


def _is_transient(error: BaseException) -> bool:
    """Retry rate limits, timeouts, conflicts, server errors and empty
    responses; fail at once on other client errors (bad request, auth,
    payment, permission, unknown model or host)."""
    if isinstance(error, openai.APIStatusError):
        return error.status_code in (408, 409, 429) or error.status_code >= 500
    return isinstance(error, (openai.APIConnectionError, openai.APITimeoutError, RuntimeError))


@retry(
    wait=wait_random_exponential(multiplier=10, max=120),
    stop=stop_after_attempt(10),
    reraise=True,
    retry=retry_if_exception(_is_transient),
)
async def _chat_completion(client: AsyncOpenAI, **kwargs):
    completion = await client.chat.completions.create(**kwargs)
    # OpenRouter can return HTTP 200 with an error body and no choices
    # (e.g. an upstream host failure); raise so the call is retried.
    if not completion.choices:
        raise RuntimeError(
            f"OpenRouter returned no choices: {(completion.model_extra or {}).get('error')}"
        )
    return completion


def _to_openrouter(message: ChatMessage) -> dict:
    """Convert a message for the request. An assistant message keeps the
    `reasoning_details` OpenRouter returned with it: Gemini 3 models reject a
    tool-call turn whose reasoning (thought signature) is not sent back."""
    converted = dict(_message_to_openai(message))
    if message["role"] == "assistant" and message.get("reasoning_details"):
        converted["reasoning_details"] = message["reasoning_details"]
    return converted


class OpenRouterLLM(LiteLLM):
    """LLM pipeline element for models served through OpenRouter."""

    @property
    def provider(self) -> str:
        return "openrouter"

    @classmethod
    def create_client(cls) -> AsyncOpenAI:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required")
        return AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)

    async def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: TaskEnvironment = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = None,
    ) -> QueryResult:
        if extra_args is None:
            extra_args = {}
        tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        extra_body = {
            "provider": {
                "order": provider_order(self.model),
                "allow_fallbacks": False,
            },
            "usage": {"include": True},
        }
        if extra_args.get("thinking"):
            extra_body["reasoning"] = {"enabled": True}

        try:
            completion = await _chat_completion(
                self.client,
                model=self.model,
                messages=[_to_openrouter(message) for message in messages],
                tools=tools or NOT_GIVEN,
                tool_choice="auto" if tools else NOT_GIVEN,
                temperature=(
                    extra_args.get("temperature", self.temperature)
                    if accepts_temperature(self.model)
                    else NOT_GIVEN
                ),
                max_tokens=self.max_tokens,
                extra_body=extra_body,
            )
        except openai.APIStatusError as error:
            raise OpenRouterRequestError(
                f"OpenRouter {error.status_code} for {self.model}: {error}"
            ) from error

        message = completion.choices[0].message
        output = _openai_to_assistant_message(message)
        reasoning_details = (message.model_extra or {}).get("reasoning_details")
        if reasoning_details:
            output["reasoning_details"] = reasoning_details
        # OpenRouter returns reasoning as `reasoning`; a host may also pass
        # `reasoning_content`, which the LiteLLM converter copies into
        # `content`. Keep reasoning out of `content` in both cases: `content`
        # is resent to the model as visible text on every later turn.
        reasoning = (message.model_extra or {}).get("reasoning") or getattr(
            message, "reasoning_content", None
        )
        if reasoning:
            output["reasoning_content"] = reasoning
            output["content"] = message.content

        # Potter's cost summary sums these fields, so missing values are 0 and
        # `cost_reported` says whether OpenRouter actually returned a cost.
        usage = completion.usage
        cost = (usage.model_extra or {}).get("cost") if usage else None
        extra_args.setdefault("usage", []).append(
            {
                "model": self.model,
                "provider": "openrouter",
                "served_by": (completion.model_extra or {}).get("provider"),
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
                "cost_usd": cost if cost is not None else 0.0,
                "cost_reported": cost is not None,
                # "length" = output cut at max_tokens. With reasoning on, the
                # reasoning shares that limit, and a cut tool call is dropped
                # by the converter without an error.
                "finish_reason": completion.choices[0].finish_reason,
            }
        )

        return QueryResult(
            query=query,
            runtime=runtime,
            env=env,
            messages=[*messages, output],
            extra_args=extra_args,
        )


LLMFactory.register_provider("openrouter", OpenRouterLLM)
