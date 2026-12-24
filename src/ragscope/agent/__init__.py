"""The search agent: a bounded LangGraph loop that looks for papers a single search missed."""

from ragscope.agent.loop import AgentConfig, AgentResult, load_agent_config, run_agent

__all__ = ["AgentConfig", "AgentResult", "load_agent_config", "run_agent"]
