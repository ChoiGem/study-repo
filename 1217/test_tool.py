from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

# 각종 tool들 정의
@tool
def add(a: int, b: int) -> int:
    """두 수, a와 b를 더하는 도구"""
    print("[tool_calling]: add 도구 호출")
    return a + b

@tool
def multiple(a: int, b: int) -> int:
    """두 수, a와 b를 곱하는 도구"""
    print("[tool_calling]: multiple 도구 호출")
    return a * b

@tool
def subtract(a: int, b: int) -> int:
    """두 수, a에서 b를 빼는 도구"""
    print("[tool_calling]: subtract 도구 호출")
    return a - b

@tool
def divide(a: int, b: int) -> int | str:
    """두 수, a를 b로 나눈 몫을 반환하는 도구. b는 0이 될 수 없음."""
    print("[tool_calling]: divide 도구 호출")
    return a // b if not b == 0 else "오류: 0으로 나눌 수 없습니다."

# tool 리스트
tools = [add, multiple, subtract, divide]
# tool 정보를 포함하고 있는 runnable 객체 (model에 가까운 무언가)
model_with_tools = model.bind_tools(tools)

# 형태만 가지고 있는 State (사실상 MessagesState의 별칭)
class State(MessagesState):
    ...

# LLM 노드
def agent(state: State):
    response = model_with_tools.invoke(state["messages"])
    return {"messages" : [response]}

# 그래프 생성기
builder = StateGraph(State)

# 노드 추가
builder.add_node("agent", agent) # LLM 노드
builder.add_node("tools", ToolNode(tools)) # tools 노드

# 엣지 추가
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition) # tools와 END를 연결해주는 router
builder.add_edge("tools", "agent") # tools_condition 가져다가 사용할 때는 무조건 "tools"로 사용

# 컴파일해서 사용할 수 있는 그래프 객체로 생성
graph = builder.compile()

response = graph.invoke({"messages" : HumanMessage("75+96의 결과에 57을 곱한 값을 10-(4+7)으로 나눈 몫은 뭐지?")})["messages"][-1]

print(response.text)