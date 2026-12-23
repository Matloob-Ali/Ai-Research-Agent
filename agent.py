import os
from datetime import date

os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"  # turns off usage tracking

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


def run_research(topic: str, api_key: str) -> str:
    @tool("web_search", max_usage_count=3)  # max 3 searches
    def web_search(query: str) -> str:
        """Search the web. Input is a short search query."""
        try:
            results = DDGS().text(query, max_results=4)
        except Exception as error:
            return f"Search failed: {error}"

        if not results:
            return "No results found. Try a different query."

        return "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
            for r in results
        )

    llm = LLM(
        model="openai/gpt-oss-120b",
        provider="openai",  # Groq speaks the same "language" as OpenAI
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        reasoning_effort="low",
        max_retries=5,  # waits and retries if Groq says "slow down"
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic on the web and write an accurate report",
        backstory="You are a careful researcher who never invents facts or links.",
        tools=[web_search],
        llm=llm,
        max_iter=6,
        allow_delegation=False,
        verbose=True,
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use the web_search tool 2 to 3 times with different queries, "
            "then write the report. Use only facts found in the search results."
        ),
        expected_output=(
            "A Markdown report of 500 to 700 words with these sections: "
            "Title, Introduction, Key Findings, Conclusion, Sources (URLs)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task])
    result = crew.kickoff(inputs={"topic": topic, "today": str(date.today())})
    return result.raw
