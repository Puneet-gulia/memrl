"""LLM provider abstraction for MemRL.

Architecture:
    User message → Memory Manager → RL decision → Retrieved context → LLM → Response

The LLM generates answers while the RL policy controls memory management.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

from memrl.utils.config import LLMConfig

logger = logging.getLogger("memrl.llm")


class LLMProvider(ABC):
    """Abstract LLM provider interface."""

    @abstractmethod
    def generate(self, prompt: str, context: str = "",
                 system_prompt: str = "") -> str:
        """Generate a response given a prompt and optional context."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class OllamaProvider(LLMProvider):
    """Ollama-based local LLM provider."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self._client = None
        self._available: Optional[bool] = None

    @property
    def name(self) -> str:
        return f"ollama:{self.config.model_name}"

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import ollama
                self._client = ollama.Client(host=self.config.ollama_host)
            except ImportError:
                logger.warning("ollama package not installed")
                raise
        return self._client

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            client = self._get_client()
            client.list()
            self._available = True
        except Exception as e:
            logger.warning("Ollama not available: %s", e)
            self._available = False
        return self._available

    def generate(self, prompt: str, context: str = "",
                 system_prompt: str = "") -> str:
        if not self.is_available():
            return "[Ollama is not available. Please start the Ollama server.]"

        full_prompt = ""
        if context:
            full_prompt += f"Relevant context from memory:\n{context}\n\n"
        full_prompt += f"User: {prompt}"

        sys_prompt = system_prompt or (
            "You are a helpful AI assistant with a managed memory system. "
            "Use the provided context to give accurate, relevant answers. "
            "If the context doesn't contain relevant information, say so."
        )

        try:
            client = self._get_client()
            response = client.chat(
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": full_prompt},
                ],
                options={"temperature": self.config.temperature},
            )
            return response["message"]["content"]
        except Exception as e:
            logger.error("Ollama generation failed: %s", e)
            return f"[Error generating response: {e}]"


class MockProvider(LLMProvider):
    """Mock LLM provider for testing and when no LLM is available."""

    @property
    def name(self) -> str:
        return "mock"

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, context: str = "",
                 system_prompt: str = "") -> str:
        if context:
            # Simple extractive answer from context
            context_lines = context.strip().split("\n")
            # Return the most relevant context line
            prompt_lower = prompt.lower()
            best_line = context_lines[0]
            best_score = 0
            for line in context_lines:
                words = set(prompt_lower.split()) & set(line.lower().split())
                if len(words) > best_score:
                    best_score = len(words)
                    best_line = line

            return f"Based on my memory: {best_line}"
        return "I don't have any relevant information in my memory about that."


class ChatAssistant:
    """LLM chat assistant with RL-managed memory.

    Integrates MemoryManager with an LLM provider to create a
    conversational agent that remembers useful information.
    """

    def __init__(
        self,
        memory_manager: Any,  # MemoryManager
        llm_provider: Optional[LLMProvider] = None,
        llm_config: Optional[LLMConfig] = None,
    ):
        from memrl.memory.manager import MemoryManager

        self.memory = memory_manager
        self.config = llm_config or LLMConfig()

        # Try providers in order
        if llm_provider is not None:
            self.llm = llm_provider
        else:
            ollama = OllamaProvider(self.config)
            if ollama.is_available():
                self.llm = ollama
                logger.info("Using Ollama provider: %s", self.config.model_name)
            else:
                self.llm = MockProvider()
                logger.info("Using Mock provider (Ollama not available)")

        self._conversation_history: list[dict[str, str]] = []

    def chat(self, user_message: str) -> dict[str, Any]:
        """Process a user message and return a response.

        Pipeline:
            1. Extract information from the user message → observe in memory
            2. Retrieve relevant context for the message
            3. Generate LLM response with context
            4. Return response with metadata

        Args:
            user_message: The user's message.

        Returns:
            Dict with 'response', 'memories_used', 'decision', etc.
        """
        # Step 1: Observe the message (store user information)
        decision = self._extract_and_store(user_message)

        # Step 2: Retrieve relevant context
        memories = self.memory.recall(user_message)
        context = self._format_context(memories)

        # Step 3: Generate response
        response = self.llm.generate(user_message, context=context)

        # Step 4: Track conversation
        self._conversation_history.append({"role": "user", "content": user_message})
        self._conversation_history.append({"role": "assistant", "content": response})

        return {
            "response": response,
            "memories_used": memories,
            "decision": decision,
            "memory_count": self.memory.store.count(),
            "memory_capacity": self.memory.store.capacity,
            "provider": self.llm.name,
        }

    def _extract_and_store(self, message: str) -> dict[str, Any]:
        """Extract factual information from a message and store it."""
        # Simple heuristic: store statements that look like facts
        # (contains "is", "are", "prefer", "like", "use", etc.)
        fact_indicators = [
            "is", "are", "prefer", "like", "use", "work", "live",
            "have", "want", "need", "my", "i am", "i'm",
        ]
        msg_lower = message.lower()

        is_factual = any(ind in msg_lower for ind in fact_indicators)

        if is_factual:
            # Estimate importance based on message characteristics
            importance = 0.5
            if any(w in msg_lower for w in ["always", "never", "important", "must"]):
                importance = 0.8
            if "?" in message:
                importance = 0.3  # Questions are less likely to be facts

            return self.memory.observe(
                text=message,
                topic=self._guess_topic(message),
                importance=importance,
            )
        return {"action": "ignore", "text": message}

    def _guess_topic(self, text: str) -> str:
        """Simple topic classification based on keywords."""
        text_lower = text.lower()
        topic_keywords = {
            "programming": ["code", "python", "java", "programming", "software", "ide", "git"],
            "food": ["food", "eat", "cook", "restaurant", "diet", "cuisine", "allergy"],
            "travel": ["travel", "trip", "visit", "country", "city", "flight"],
            "health": ["health", "exercise", "doctor", "sleep", "medicine", "workout"],
            "finance": ["money", "salary", "bank", "invest", "budget", "finance"],
        }
        best_topic = "general"
        best_count = 0
        for topic, keywords in topic_keywords.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > best_count:
                best_count = count
                best_topic = topic
        return best_topic

    def _format_context(self, memories: list[dict[str, Any]]) -> str:
        """Format retrieved memories as context for the LLM."""
        if not memories:
            return ""
        lines = []
        for i, mem in enumerate(memories, 1):
            lines.append(f"Memory {i}: {mem['text']}")
        return "\n".join(lines)

    @property
    def conversation_history(self) -> list[dict[str, str]]:
        return list(self._conversation_history)

    def reset(self) -> None:
        """Reset conversation and memory."""
        self._conversation_history.clear()
        self.memory.clear()
