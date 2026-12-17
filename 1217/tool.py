from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

@tool
def add(a: int, b: int) -> int:
    """두 수를 더하는 도구"""
    return a + b

# result = add.invoke({"a" : 1, "b" : 2})

# print(result)

tools = [add]
model_with_tools = model.bind_tools(tools)

response = model_with_tools.invoke("75+96은 뭐지?")

print(response)

called_tool = response.tool_calls[0]

tool_name = called_tool["name"]
arg = called_tool["args"]

tool_dict = {"add" : add}

result = tool_dict[tool_name].invoke(arg)

print(result)