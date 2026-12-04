import os

from strands import Agent, tool
from strands.vended_tools import file_editor
from strands.vended_tools.web_fetch import web_fetch
from strands.models.openai import OpenAIModel


@tool
def query_book_database(query: str) -> str:
    """
    A tool that queries a database and returns the results.
    """

    database = {
        "Harry Potter": "Harry Potter is a series of seven fantasy novels written by British author J.K. Rowling - $13.99 - In Stock",
        "The Great Gatsby": "The Great Gatsby is a 1925 novel written by American author F. Scott Fitzgerald - $10.99 - In Stock",
        "To Kill a Mockingbird": "To Kill a Mockingbird is a novel by Harper Lee published in 1960 - $12.99 - Out of Stock",
        "Hunger Games": "The Hunger Games is a trilogy of young adult dystopian novels written by Suzanne Collins - $14.99 - In Stock",
        "1984": "1984 is a dystopian social science fiction novel and cautionary tale, written by the English writer George Orwell - $9.99 - Out of Stock",
        "I Survived the Sinking of the Titanic, 1912": "I Survived the Sinking of the Titanic, 1912 is a historical fiction novel by Lauren Tarshis - $11.99 - In Stock",
    }

    key = query.lower()
    matches = [info for product_key, info in database.items() if product_key in key]
    if matches:
        return "\n".join(matches)
    return f"No products found matching '{query}'. Available: Harry Potter, The Great Gatsby, Hunger Games, I Survived the Sinking of the Titanic, 1912."

groq_model = OpenAIModel(
    client_args={
        "api_key": os.environ.get("GROQ_API_KEY"),
        "base_url": "https://api.groq.com/openai/v1",
    },
    model_id="openai/gpt-oss-20b",  # Any active Groq model ID
    params={
        "temperature": 0.7,
        "max_tokens": 1000,
    }
)

prompt = """You are a helpful AI agent that can answer questions and perform tasks using the tools provided. You are also a product research analyst. You help the team understand market positioning by comparing competitor pricing with our internal catalog.
You have access to the following tools:
1. query_book_database: A tool that queries a database and returns the results.
2. file_editor: A tool that can read and write files.
3. web_fetch: A tool that can fetch content from the web.
When answering questions, you should use the tools when appropriate. If a question can be answered using the tools, you should use them. If a question cannot be answered using the tools, you should answer it to the best of your ability using your own knowledge. 
If you are unsure about an answer, you should say "I don't know" rather than making up an answer.
You should also provide a brief explanation of how you arrived at your answer, including which tools you used and how you used them. If you use a tool, you should provide the output of the tool in your answer.
"""

agent = Agent(
    model=groq_model,
    tools=[query_book_database, file_editor, web_fetch],
    system_prompt=prompt
)

result = agent("Research what books are trending on the market and compare it against our offerings. Give any suggestions which we can add to our stock. Provide a summary of your findings and save it to report.md in the current directory.")