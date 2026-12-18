import asyncio
import json
import os

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

mcp_client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "http",
            "url": "https://mcp.tavily.com/mcp",
            "headers": {
                "Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}",
            },
        }
    }
)


async def get_tools():
    tools = await mcp_client.get_tools()
    return tools


async def test_search(query: str):

    query_dict = {
        "query": query,
        "max_results": 3,
        "search_depth": "basic",
    }
    tools = await mcp_client.get_tools()
    for tool in tools:
        if tool.name == "tavily_search":
            result = await tool.ainvoke(query_dict)
            result_dict = json.loads(result[0]["text"])

            for result in result_dict["results"]:
                print(result["title"])
                print(result["url"])


if __name__ == "__main__":
    asyncio.run(test_search("What is the capital of France?"))
