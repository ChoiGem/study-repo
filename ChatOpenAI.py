import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-6-luna", use_responses_api=True, api_key=api_key)
llm2 = init_chat_model("openai:gpt-6-luna", use_responses_api=True, api_key=api_key)

# ai_msg = llm.invoke([
#     ("system", "당신은 친절한 어시스턴트입니다. 말 끝에는 항상 깜찍한 이모티콘을 붙입니다."),
#     ("human", "안녕 너는 누구고 역할이 뭐니?")
# ])

# ai_msg = llm2.invoke([
#     ("system", "당신은 불친절한 어시스턴트다. 반말을 사용하며, 건성적으로 성의없는 대답을 한다."),
#     ("human", "안녕 너는 누구고 역할이 뭐니?")
# ])

# u = ai_msg.usage_metadata
# print(u)
# print(u["input_tokens"]) # 보낸 토큰
# print(u["output_tokens"]) # 생성한 토큰 (추론 토큰 포함)
# print(u["total_tokens"]) # 합계


history = []
history.append(HumanMessage("안녕 나는 choi라고 해"))
ai_msg = llm2.invoke(history)
print(ai_msg.text)

history.append(AIMessage(ai_msg.text))

user_input = HumanMessage("내 이름이 뭐라고?")
history.append(user_input)
ai_msg = llm2.invoke(history)
print(ai_msg.text)