from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_tavily import TavilySearch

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

search = TavilySearch(max_result=5)

# tool 리스트
tools = [add, multiple, subtract, divide, search]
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

system_prompt = SystemMessage("""
당신은 전문적인 보고서 작성 에이전트입니다.
오늘의 날짜는 26년 12월 17일 입니다.

1. 사용자가 요청한 주제에 대해 웹 검색을 수행하세요.
2. 보고서를 작성할 충분한 정보가 모이지 않았다면, 웹 검색을 다시 시도하세요.
3. 주요 주장에는 출처 url을 반드시 남기세요.
4. 확인되지 않은 정보는 추측하거나 기록하지 마세요.

보고서 형식은 아래를 따라 작성하세요.
---
- 제목
- 개요
- 주요 조사 내용
- 분석 시사점
- 결론
- reference
""")
user_input = HumanMessage("최근에 평년보다 높은 온도를 보이는 이유와 전년 대비 기온에 대한 비교에 대한 보고서를 써줄래?")
response = graph.invoke({"messages" : [system_prompt, user_input]})["messages"][-1]

print(response.text)