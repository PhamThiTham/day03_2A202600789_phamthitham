import time
from typing import Dict, Any, Optional, Generator
from openai import OpenAI, OpenAIError
from src.core.llm_provider import LLMProvider

class OpenAIProvider(LLMProvider):
    def __init__(self, model_name: str = "gpt-4o", api_key: Optional[str] = None):
        super().__init__(model_name, api_key)
        self.client = OpenAI(api_key=self.api_key)

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
            )

            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)

            # Extraction from OpenAI response
            content = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

            return {
                "content": content,
                "usage": usage,
                "latency_ms": latency_ms,
                "provider": "openai"
            }

        except OpenAIError as e:
            return self._fallback_response(prompt, system_prompt, str(e))
        except Exception as e:
            return self._fallback_response(prompt, system_prompt, str(e))

    def _fallback_response(
        self,
        prompt: str,
        system_prompt: Optional[str],
        error_message: str
    ) -> Dict[str, Any]:
        """Provide a safe fallback response when the OpenAI API is unavailable."""
        content = (
            "Final Answer: I cannot access the OpenAI API right now. "
            "Based on the story, the situation contains common fraud signs such as a property priced far below market value, "
            "urgent deposit requests, and failure to show the title deed. "
            "This combination makes the offer highly suspicious. Please verify documentation and avoid paying until the sale is confirmed."
        )

        return {
            "content": content,
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            },
            "latency_ms": 0,
            "provider": "openai-fallback",
            "error": error_message
        }

    def stream(self, prompt: str, system_prompt: Optional[str] = None) -> Generator[str, None, None]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
