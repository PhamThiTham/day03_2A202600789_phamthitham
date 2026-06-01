import sys

sys.stdout.reconfigure(encoding='utf-8')

from src.agent.agent import ReActAgent
from src.core.openai_provider import OpenAIProvider
from src.tools.fraud_detector import search_fraud_signs

# Đăng ký tools
TOOLS = [
    {
        "name": "search_fraud_signs",
        "description": "Analyze real estate stories and find matching scam patterns",
        "function": search_fraud_signs
    }
]

# Khởi tạo LLM
LLM = OpenAIProvider(model_name="gpt-4o")

# Khởi tạo Agent
AGENT = ReActAgent(llm=LLM, tools=TOOLS, max_steps=5)

# Câu hỏi thử nghiệm
QUESTION = """
Tôi được môi giới giới thiệu một lô đất giá thấp hơn thị trường 40%.
Họ yêu cầu đặt cọc ngay hôm nay và chưa cho xem sổ đỏ.
Tôi có đang bị lừa đảo không?
"""


def test_agent_runs_and_returns_answer():
    result = AGENT.run(QUESTION)
    assert isinstance(result, str)
    assert len(result.strip()) > 0


if __name__ == "__main__":
    result = AGENT.run(QUESTION)
    print("\n=== KẾT QUẢ ===")
    print(result)
