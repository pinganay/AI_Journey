import os

from strands import Agent
from strands.models.openai import OpenAIModel

groq_model = OpenAIModel(
    client_args={
        "api_key": os.environ.get("GROQ_API_KEY"),
        "base_url": "https://api.groq.com/openai/v1",
    },
    model_id="openai/gpt-oss-120b",  # Any active Groq model ID
    params={
        "temperature": 0.7,
        "max_tokens": 2048,
    }
)

agent = Agent(model=groq_model)
agent("Explain what an AI agent is and how it works.")