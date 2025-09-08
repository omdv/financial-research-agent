"""Helper functions for the Deep Research agent."""
import os
import zoneinfo
from datetime import datetime

from langchain_core.runnables import RunnableConfig

from open_deep_research.configuration import Configuration

def get_today_str(config: RunnableConfig = None) -> str:
  """Get today's date as a formatted string."""
  configurable = Configuration.from_runnable_config(config)
  agent_timezone = configurable.agent_timezone
  return datetime.now(tz=zoneinfo.ZoneInfo(agent_timezone)).strftime("%Y-%m-%d")

def get_api_key_for_model(model_name: str,_: RunnableConfig = None) -> str | None:
  """Get API key for a specific model provider."""
  # Extract provider from model name (e.g., "openai:gpt-4" -> "openai")
  provider = model_name.split(":")[0] if ":" in model_name else model_name

  # Map providers to environment variable names
  provider_key_mapping = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "fmp": "FMP_API_KEY",
  }

  env_var = provider_key_mapping.get(provider.lower())
  if env_var:
    return os.getenv(env_var)
  return None

def get_model_token_limit(model: str) -> int | None:
  """Get token limit for a given model."""
  # Common model token limits
  token_limits = {
    "gpt-4": 8192,
    "gpt-4-turbo": 128000,
    "gpt-4o": 128000,
    "gpt-4.1": 128000,
    "gpt-4.1-mini": 128000,
    "claude-3-sonnet": 200000,
    "claude-3-opus": 200000,
    "claude-3-haiku": 200000,
    "claude-3.5-sonnet": 200000,
    "gemini-pro": 128000,
    "gemini-1.5-pro": 128000,
  }

  # Extract model name after provider prefix
  model_name = model.split(":")[-1] if ":" in model else model
  return token_limits.get(model_name.lower())


def is_token_limit_exceeded(error: Exception, _: str) -> bool:
  """Check if error is due to token limit exceeded."""
  error_str = str(error).lower()
  token_error_keywords = [
    "token limit",
    "context length",
    "maximum context",
    "too many tokens",
    "input too long",
  ]
  return any(keyword in error_str for keyword in token_error_keywords)
