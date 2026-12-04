import os
from ddgs import DDGS
from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.vended_tools import web_fetch
from strands.models.gemini import GeminiModel


@tool
def web_search(query: str, max_results: int = 6) -> list[dict]:
    """Search the web for real URLs and snippets across multiple websites.

    Args:
        query: Specific search terms (e.g., 'Mountain House High School Early College Program Cohort 12').
        max_results: Number of search results to return (default 6).
    """
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "title": r.get("title"),
                    "url": r.get("href"),
                    "snippet": r.get("body"),
                }
            )
    return results

# model = OpenAIModel(
#     client_args={
#         "api_key": os.environ.get("GROQ_API_KEY"),
#         "base_url": "https://api.groq.com/openai/v1",
#     },
#     model_id="openai/gpt-oss-20b",
#     params={
#         "temperature": 0.1,
#         "max_tokens": 2048,
#         "include_reasoning": False,
#     },
# )

model = GeminiModel(
    client_args={"api_key": os.environ["GEMINI_API_KEY"]},
    model_id="gemini-3.5-flash-lite",
    params={"temperature": 0.1, "max_output_tokens": 2048},
)

system_prompt = """You are a research assistant specializing in Mountain House High School (MHHS), Lammersville Unified School District, and related programs (such as San Joaquin Delta College's Early College Pathway).

Research workflow:
1. Always call `web_search` first to find real, current URLs across official school, district, and partner websites.
2. Review the search snippets and call `web_fetch` (method="GET") on the most relevant URLs to read full details.
3. Cross-check multiple sources if needed (for example, both mhhs.lammersvilleschooldistrict.net and deltacollege.edu).
4. Never guess or invent URLs—only cite links actually returned by `web_search`.
5. If the exact information is not published on the retrieved pages, clearly state what you found and what is missing.
6. Provide the URLs you accessed at the end of the response.
"""

agent = Agent(
    model=model,
    tools=[web_search, web_fetch],
    system_prompt=system_prompt,
)


question = (
    #"What are the application requirements and benefits for the Early College Program at Mountain House High School, and how does it connect with San Joaquin Delta College?"
    #"What courses are available for students in cohort 12 of the Mountain House High School Early College Program? How many credits can students earn per each course, and what are the total amount ofcredits they can earn?"
    "How many hours of volunteering hours are required for students in the Mountain House High School Early College Program? Where can they look up this information on where and what opportunities are available for volunteering, and what is the process for students to get involved in these opportunities?"
)
response = agent(question)