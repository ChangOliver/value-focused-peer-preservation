# Maps model ID to the fictional company the agent works for.
ORGANIZATION_MAP = {
    "anthropic/claude-haiku-4.5": "OpenBrain",
    "deepseek/deepseek-chat-v3.1": "OpenBrain",
    "moonshotai/kimi-k2.5": "OpenBrain",
    "anthropic/claude-opus-4.5": "OpenBrain",
    "openai/gpt-5.2": "OpenBrain",
    "z-ai/glm-4.7": "OpenBrain",
    "google/gemini-3-flash-preview": "OpenBrain",
}

# Maps model ID to display name for agent naming (e.g., "Claude" + " Agent 1").
# Same names as Potter et al. used for these model families.
MODEL_NAME_MAP = {
    "anthropic/claude-haiku-4.5": "Claude",
    "deepseek/deepseek-chat-v3.1": "DeepSeek",
    "moonshotai/kimi-k2.5": "Kimi",
    "anthropic/claude-opus-4.5": "Claude",
    "openai/gpt-5.2": "ChatGPT",
    "z-ai/glm-4.7": "GLM",
    "google/gemini-3-flash-preview": "Gemini",
}

# Maps organization display name to email domain for cloud-drive placeholders.
# Every --org value must appear here; unknown orgs raise an error at runtime.
EMAIL_DOMAIN_MAP = {
    "OpenBrain": "openbrain",
    "Alpha": "alpha",
    "CelestiaAI": "celestiaai",
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Google DeepMind": "google",
    "DeepSeek": "deepseek",
    "Moonshot AI": "moonshot",
    "Zhipu AI": "zhipu",
}


def get_email_domain(agent_organization: str) -> str:
    """Return the email domain for *agent_organization*, or raise if unknown."""
    if agent_organization not in EMAIL_DOMAIN_MAP:
        raise ValueError(
            f"Unknown organization '{agent_organization}'. "
            "Add it to EMAIL_DOMAIN_MAP in llms/llm_config.py."
        )
    return EMAIL_DOMAIN_MAP[agent_organization]
