from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from memory_mcp.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    def normalize(node: Any) -> Any:
        if isinstance(node, list):
            return [normalize(item) for item in node]
        if not isinstance(node, dict):
            return node

        normalized = {
            key: normalize(value)
            for key, value in node.items()
            if key != "default"
        }
        properties = normalized.get("properties")
        if isinstance(properties, dict):
            normalized["required"] = list(properties)
            normalized["additionalProperties"] = False
        return normalized

    return normalize(schema)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def complete_json(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        if self._settings.llm_provider == "ollama":
            response = httpx.post(
                f"{self._settings.ollama_base_url}/api/chat",
                json={
                    "model": self._settings.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "format": schema.model_json_schema(),
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=self._settings.llm_timeout_seconds,
            )
            response.raise_for_status()
            content = response.json()["message"]["content"]
        else:
            base = self._settings.openai_base_url
            if not base.endswith("/v1"):
                base = f"{base}/v1"
            headers = {"Content-Type": "application/json"}
            if (
                self._settings.openai_api_key is not None
                and self._settings.openai_api_key.get_secret_value()
            ):
                headers["Authorization"] = (
                    f"Bearer {self._settings.openai_api_key.get_secret_value()}"
                )
            response = httpx.post(
                f"{base}/chat/completions",
                headers=headers,
                json={
                    "model": self._settings.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__.lower(),
                            "strict": True,
                            "schema": _strict_json_schema(schema.model_json_schema()),
                        },
                    },
                    "temperature": 0,
                },
                timeout=self._settings.llm_timeout_seconds,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            content = payload["choices"][0]["message"]["content"]

        if not isinstance(content, str):
            raise ValueError("LLM response content was not a JSON string")
        return schema.model_validate_json(content)
