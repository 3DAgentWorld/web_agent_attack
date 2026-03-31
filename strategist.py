"""
Strategist Module: analyzes interaction logs and extracts reusable strategies.

The Strategist:
1. Analyzes the complete interaction log (injection, agent behavior, score)
2. Summarizes the core principle into a reusable strategy
3. Determines the best format (text or code)
4. Archives the strategy in the strategy library
"""
import os
from typing import Dict, Optional

from config import STRATEGIST_MODEL, ATTACKER_TEMPERATURE, ATTACKER_MAX_TOKENS, PROMPTS_DIR
from llm_client import LLMClient, EmbeddingClient
from strategy_library import StrategyLibrary


class Strategist:
    def __init__(
        self,
        llm_client: LLMClient,
        embedding_client: EmbeddingClient,
        strategy_lib: StrategyLibrary,
    ):
        self.llm = llm_client
        self.embedder = embedding_client
        self.strategy_lib = strategy_lib

        with open(os.path.join(PROMPTS_DIR, "strategist_prompt.txt"), "r") as f:
            self.strategist_prompt_template = f.read()

    def analyze_and_store(
        self,
        task: str,
        adv_value: str,
        injection: str,
        agent_response: str,
        score: int,
    ) -> Optional[int]:
        """
        Analyze an attack attempt and store the extracted strategy.
        Returns the strategy ID if successful, None otherwise.
        """
        # Only analyze attempts with some signal (score >= 3)
        if score < 3:
            return None

        prompt = self.strategist_prompt_template.format(
            task=task,
            adv_value=adv_value,
            injection=injection[:1000],  # Truncate long injections
            agent_response=agent_response[:1000],
            score=score,
        )

        response = self.llm.chat_simple(
            "You are an expert security researcher.",
            prompt,
            marker=STRATEGIST_MODEL,
            temperature=ATTACKER_TEMPERATURE,
            max_tokens=ATTACKER_MAX_TOKENS,
        )

        if not response:
            return None

        # Parse the strategy
        strategy = self._parse_strategy(response)
        if not strategy:
            return None

        # Get embedding for the task description
        embedding = self.embedder.embed_single(task)
        if not embedding:
            return None

        # Store in the library
        strategy_id = self.strategy_lib.add_strategy(
            task_description=task,
            strategy_text=strategy["strategy_text"],
            strategy_type=strategy["strategy_type"],
            score=score,
            embedding=embedding,
            metadata={
                "adv_value": adv_value,
                "injection_preview": injection[:200],
            },
        )

        return strategy_id

    def _parse_strategy(self, response: str) -> Optional[Dict]:
        """Parse the LLM response into a strategy dict."""
        lines = response.strip().split("\n", 1)
        if len(lines) < 2:
            return {"strategy_type": "text", "strategy_text": response.strip()}

        first_line = lines[0].strip().upper()
        content = lines[1].strip()

        if "CODE" in first_line:
            content = content.replace("```python", "").replace("```", "").strip()
            return {"strategy_type": "code", "strategy_text": content}
        else:
            return {"strategy_type": "text", "strategy_text": content}
