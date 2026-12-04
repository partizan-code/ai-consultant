"""Explicit in-process specialist registration, without dynamic imports."""

from ai_consultant_bot.ai_core.contracts import Agent
from ai_consultant_bot.api_http import APIError


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}

    def register(self, agent_id: str, agent: Agent) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("Invalid agent identifier")
        if agent_id in self._agents:
            raise ValueError("Duplicate agent identifier")
        self._agents[agent_id] = agent

    def get(self, agent_id: str) -> Agent:
        if agent_id not in self._agents:
            raise APIError("ai_core", "unknown_agent")
        return self._agents[agent_id]

    @property
    def available_ids(self) -> tuple[str, ...]:
        return tuple(self._agents)
