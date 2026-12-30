from dotenv import load_dotenv
load_dotenv()

from ddgs import DDGS
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver


model = ChatGroq(model="openai/gpt-oss-20b",)

memory = MemorySaver()

@tool
def web_search(query: str) -> str:
    """Search the web for latest or unknown information."""
    try:
        results = DDGS().text(query, max_results=5)
        return "\n\n".join(
            f"{r['title']}\n{r['body']}\n{r['href']}" for r in results
        )
    except Exception as e:
        return f"Search failed: {e}"

agent = create_agent(
    model=model,
    tools=[web_search],   # this is the main missing line
    checkpointer=memory,
    system_prompt="You are a helpful agent. Use the web_search tool for latest or unknown information.",
)


while True:
    query = input("User: ")
    if query.lower() == "quit":
        print("Good Bye 👋")
        break

    response = agent.invoke(
                {"messages":[{"role":"user", "content":query}]}, 
                {"configurable": {"thread_id": "1"}}, 
            )
    print("AI:",  response["messages"][-1].content)