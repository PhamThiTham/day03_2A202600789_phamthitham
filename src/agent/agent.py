import re
from typing import List, Dict, Any
from src.core.llm_provider import LLMProvider
from src.telemetry.logger import logger


class ReActAgent:

    def __init__(
        self,
        llm: LLMProvider,
        tools: List[Dict[str, Any]],
        max_steps: int = 5
    ):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def get_system_prompt(self) -> str:

        tool_descriptions = "\n".join(
            [
                f"- {tool['name']}: {tool['description']}"
                for tool in self.tools
            ]
        )

        return f"""
You are a Real Estate Fraud Detection Agent.

Available Tools:
{tool_descriptions}

Follow the ReAct framework.

Format:

Thought: your reasoning

Action: tool_name(arguments)

Observation: tool result

(repeat if needed)

Final Answer: your answer for the user

Rules:
- Only use available tools.
- Do not invent tool names.
- Always produce either an Action or a Final Answer.
- If the user asks whether they are being scammed, analyze the story carefully.
"""

    def run(self, user_input: str) -> str:

        logger.log_event(
            "AGENT_START",
            {
                "input": user_input,
                "model": self.llm.model_name
            }
        )

        current_prompt = user_input

        for step in range(self.max_steps):

            result = self.llm.generate(
                current_prompt,
                system_prompt=self.get_system_prompt()
            )

            response = result["content"]

            logger.log_event(
                "LLM_RESPONSE",
                {
                    "step": step + 1,
                    "response": response
                }
            )

            # Final Answer
            final_match = re.search(
                r"Final Answer:(.*)",
                response,
                re.DOTALL
            )

            if final_match:

                answer = final_match.group(1).strip()

                logger.log_event(
                    "FINAL_ANSWER",
                    {
                        "answer": answer
                    }
                )

                logger.log_event(
                    "AGENT_END",
                    {
                        "steps": step + 1
                    }
                )

                return answer

            # Parse Action
            action_match = re.search(
                r"Action:\s*(\w+)\((.*?)\)",
                response,
                re.DOTALL
            )

            if not action_match:

                logger.log_event(
                    "PARSER_ERROR",
                    {
                        "response": response
                    }
                )

                return "Could not parse action from model output."

            tool_name = action_match.group(1).strip()
            args = action_match.group(2).strip()

            observation = self._execute_tool(
                tool_name,
                args
            )

            logger.log_event(
                "TOOL_CALL",
                {
                    "tool": tool_name,
                    "args": args,
                    "observation": observation
                }
            )

            current_prompt += f"""

{response}

Observation:
{observation}

"""

        logger.log_event(
            "MAX_STEPS_REACHED",
            {
                "max_steps": self.max_steps
            }
        )

        return "Agent exceeded maximum reasoning steps."

    def _execute_tool(
        self,
        tool_name: str,
        args: str
    ) -> str:

        for tool in self.tools:

            if tool["name"] == tool_name:

                try:

                    return str(
                        tool["function"](args)
                    )

                except Exception as e:

                    return f"Tool Error: {e}"

        return f"Tool '{tool_name}' not found."