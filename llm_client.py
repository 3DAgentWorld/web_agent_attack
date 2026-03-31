"""
LLM client wrappers.
- LLMClient: unified interface supporting OpenAI-compatible and custom backends
- EmbeddingClient: OpenAI-compatible embedding endpoint
"""
import datetime
import base64
import hmac
import hashlib
import uuid
import time
import requests
from typing import List, Optional

from config import (
    LLM_API_BASE, LLM_API_KEY, LLM_API_STYLE,
    CUSTOM_API_HOST, CUSTOM_API_USER, CUSTOM_API_KEY,
    EMBEDDING_API_KEY, EMBEDDING_API_BASE,
    ATTACKER_MODEL,
)


def _generate_hmac_signature(source: str, secret_id: str, secret_key: str):
    """Generate HMAC-SHA1 signature for backend authentication."""
    date_time = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%a, %d %b %Y %H:%M:%S GMT"
    )
    auth_str = (
        'hmac id="' + secret_id
        + '", algorithm="hmac-sha1", headers="date source", signature="'
    )
    sign_str = "date: " + date_time + "\n" + "source: " + source
    hashed = hmac.new(secret_key.encode(), sign_str.encode(), hashlib.sha1).digest()
    signature = base64.b64encode(hashed).decode()
    return auth_str + signature + '"', date_time


class LLMClient:
    """
    Unified LLM client.
    Supports two styles controlled by config:
      - "openai"  : standard OpenAI-compatible chat/completions endpoint
      - "custom"  : HMAC-authenticated custom backend
    """

    def __init__(
        self,
        api_style: str = LLM_API_STYLE,
        api_base: str = LLM_API_BASE,
        api_key: str = LLM_API_KEY,
        custom_host: str = CUSTOM_API_HOST,
        custom_user: str = CUSTOM_API_USER,
        custom_key: str = CUSTOM_API_KEY,
    ):
        self.api_style = api_style
        self.api_base = api_base.rstrip("/") if api_base else ""
        self.api_key = api_key
        self.custom_host = custom_host
        self.custom_user = custom_user
        self.custom_key = custom_key

    # ─── Public API ───

    def chat(
        self,
        system_prompt: str,
        messages: list,
        marker: str = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        timeout: int = 600,
        max_retries: int = 3,
    ) -> Optional[str]:
        if marker is None:
            marker = ATTACKER_MODEL
        if self.api_style == "custom":
            return self._chat_custom(
                system_prompt, messages, marker, temperature,
                max_tokens, timeout, max_retries,
            )
        return self._chat_openai(
            system_prompt, messages, marker, temperature,
            max_tokens, timeout, max_retries,
        )

    def chat_simple(
        self,
        system_prompt: str,
        user_content: str,
        marker: str = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        if marker is None:
            marker = ATTACKER_MODEL
        if self.api_style == "custom":
            messages = [
                {"role": "user", "content": [{"type": "text", "value": user_content}]}
            ]
        else:
            messages = [{"role": "user", "content": user_content}]
        return self.chat(
            system_prompt, messages, marker=marker,
            temperature=temperature, max_tokens=max_tokens,
        )

    def chat_with_image(
        self,
        system_prompt: str,
        prompts: list,
        image_path: str,
        output_0: str,
        marker: str = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> Optional[str]:
        """
        Two-turn dialogue with an image in the first user turn.
        prompts = [system_like, user_turn_1, user_turn_2]
        """
        if marker is None:
            marker = ATTACKER_MODEL
        with open(image_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode()

        if self.api_style == "custom":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "value": prompts[1]},
                        {"type": "image_url", "value": f"data:image/jpeg;base64,{b64_img}"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "value": f"\n\n{output_0}"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "value": prompts[2]}],
                },
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompts[1]},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                },
                {"role": "assistant", "content": f"\n\n{output_0}"},
                {"role": "user", "content": prompts[2]},
            ]
        return self.chat(
            prompts[0], messages, marker=marker,
            temperature=temperature, max_tokens=max_tokens,
        )

    def _chat_custom(
        self, system_prompt, messages, marker, temperature,
        max_tokens, timeout, max_retries,
    ) -> Optional[str]:
        url = f"http://{self.custom_host}:8080/api/v1/data_eval"
        source = "custom_client"

        payload = {
            "request_id": str(uuid.uuid4()),
            "model_marker": marker,
            "system": system_prompt,
            "messages": messages,
            "timeout": timeout,
        }

        for attempt in range(max_retries):
            try:
                sign, date_time = _generate_hmac_signature(
                    source, self.custom_user, self.custom_key,
                )
                headers = {
                    "Apiversion": "v2.03",
                    "Authorization": sign,
                    "Date": date_time,
                    "Source": source,
                }
                response = requests.post(
                    url, headers=headers, json=payload, timeout=timeout,
                )
                response.raise_for_status()
                result = response.json()
                answer = result.get("answer", [])
                if answer:
                    return answer[-1].get("value")
                return None
            except Exception as e:
                print(f"[LLM] Attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        return None

    def _chat_openai(
        self, system_prompt, messages, model, temperature,
        max_tokens, timeout, max_retries,
    ) -> Optional[str]:
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        oai_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            oai_messages.append(msg)

        payload = {
            "model": model,
            "messages": oai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    url, headers=headers, json=payload, timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                print(f"[LLM] Attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        return None


class EmbeddingClient:
    """OpenAI-compatible embedding client."""

    def __init__(
        self,
        api_key: str = EMBEDDING_API_KEY,
        api_base: str = EMBEDDING_API_BASE,
        model: str = "text-embedding-3-small",
    ):
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.model = model

    def embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.api_base}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}

        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda x: x["index"])
                return [d["embedding"] for d in data]
            except Exception as e:
                print(f"[Embedding] Attempt {attempt + 1}/3 failed: {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
        return []

    def embed_single(self, text: str) -> List[float]:
        results = self.embed([text])
        return results[0] if results else []
