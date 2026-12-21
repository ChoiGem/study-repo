"""LangSmith Studio 실습: 문화유산 해설 도우미 Agent 만들기.

각 단계의 설명을 읽고, 주석 아래에 직접 코드를 채워 보세요.
다 채운 뒤 터미널에서 `langgraph dev`를 실행하면 Studio에서 열립니다.

주의: langgraph.json이 `./agent.py:agent`를 가리키므로,
      맨 마지막에 `agent`라는 이름의 변수가 반드시 있어야 합니다.
"""
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import chromadb
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import create_agent


# ══════════════════════════════════════════════════════
# 1단계. 경로와 환경 변수
# ══════════════════════════════════════════════════════
# - 이 파일이 있는 폴더를 BASE_DIR로 잡는다. (Path(__file__).resolve().parent)
#   Studio가 어느 폴더에서 실행되어도 data 폴더를 찾기 위해서이다.
# - BASE_DIR 안의 .env 파일을 load_dotenv로 읽어 API 키를 환경 변수로 등록한다.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")  # .env의 API 키를 환경 변수로 등록

# ══════════════════════════════════════════════════════
# 2단계. 설정 값
# ══════════════════════════════════════════════════════
# 아래 값을 변수로 만든다.
#   DATA_DIR       : 저장소 3개가 들어 있는 폴더 (BASE_DIR / "data" / "heritage")
#   COLLECTION     : Chroma 컬렉션 이름 ("heritage")
#   CATALOG_PATH   : Data Catalog 파일 (DATA_DIR 안의 catalog.csv)
#   OBJECT_DIR     : Object Store 폴더 (DATA_DIR 안의 object_store)
#   EMBED_MODEL    : 임베딩 모델 이름 ("text-embedding-3-small")
#   SEARCH_COLUMNS : find_documents가 글자를 찾을 카탈로그 열
#                    (["title", "region", "era", "type", "format"])
#   SYSTEM_PROMPT  : Agent의 역할과 도구 사용 규칙. 아래 네 가지를 담는다.
#       1) 문화유산·박물관 해설 도우미라는 역할
#       2) 자료 내용을 묻는 질문에는 먼저 search_chunks로 근거 chunk를 찾는다
#       3) 문서 목록은 find_documents로, 원문은 open_original로 확인한다
#       4) 도구 결과에 없는 내용은 추측하지 않고 자료에 없다고 답하고,
#          답의 근거로 쓴 문서의 doc_id를 doc_ids에 담는다
DATA_DIR = BASE_DIR / "data" / "heritage"
COLLECTION = "heritage"
CATALOG_PATH = DATA_DIR / "catalog.csv"
OBJECT_DIR = DATA_DIR / "object_store"
EMBED_MODEL = "text-embedding-3-small"
SEARCH_COLUMNS = ["title", "region", "era", "type", "format"]
SYSTEM_PROMPT = """
너는 문화유산·박물관 해설 도우미다.

규칙:
1. 자료 내용을 묻는 질문에는 반드시 먼저 search_chunks로 근거 chunk를 찾는다.
2. 어떤 문서가 있는지는 find_documents로, 원문 확인은 open_original로 한다.
3. 도구 결과에 없는 내용은 추측하지 말고 "자료에 없습니다"라고 답한다.
4. 답의 근거로 쓴 문서의 doc_id를 doc_ids에 담는다.
"""

# ══════════════════════════════════════════════════════
# 3단계. 저장소 3개 연결
# ══════════════════════════════════════════════════════
# 세 가지를 만든다.
#   embeddings : OpenAIEmbeddings(model=EMBED_MODEL)  질문을 벡터로 바꾸는 모델
#   collection : chromadb.PersistentClient(path=...)로 DATA_DIR / "chroma_db"를 열고,
#                .get_collection(COLLECTION)으로 컬렉션을 가져온다. (Vector Database)
#                PersistentClient의 path는 문자열이어야 하므로 str(...)로 감싼다.
#   catalog    : pd.read_csv(CATALOG_PATH)  문서 목록 표 (Data Catalog)
embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
collection = chromadb.PersistentClient(path=str(DATA_DIR / "chroma_db")).get_collection(COLLECTION)
catalog = pd.read_csv(CATALOG_PATH)

# ══════════════════════════════════════════════════════
# 4단계. object:// 주소를 실제 경로로 바꾸는 함수 (보안 검사 포함)
# ══════════════════════════════════════════════════════
# get_object(uri: str) -> Path 함수를 만든다.
#   1) uri가 "object://"로 시작하지 않으면 ValueError를 낸다.
#   2) OBJECT_DIR의 절대 경로(.resolve())를 root로 둔다.
#   3) uri에서 "object://" 접두사를 떼고(removeprefix) root에 붙인 뒤 .resolve()로
#      ".."을 풀어 절대 경로 path를 만든다.
#   4) path가 root 안에 있지 않으면(is_relative_to) ValueError를 낸다.
#      -> Object Store 폴더 밖의 파일을 못 열게 막는 검사이다.
#   5) 안전하면 path를 반환한다.
def get_object(uri: str) -> Path:
      if not uri.startswith("object://"):
            raise ValueError("uri가 올바르지 않습니다.")

      root = OBJECT_DIR.resolve()

      relative = uri.removeprefix("object://")   # 접두사 떼기
      path = (root / relative).resolve()         # root에 붙이고 절대 경로로 정리

      if not path.is_relative_to(root):
            raise ValueError("path가 root안에 있지 않습니다.")

      return path

# ══════════════════════════════════════════════════════
# 5단계. 도구 ① search_chunks (Vector Database 검색)
# ══════════════════════════════════════════════════════
# (a) 입력 검증 클래스 SearchArgs(BaseModel)를 만든다.
#       query   : str, 1글자 이상 (Field(min_length=1, ...))
#       k       : int, 기본 3, 1~30 (Field(default=3, ge=1, le=30, ...))
#       doc_ids : list[str] | None, 기본 None
#                 None이면 전체 문서에서, 빈 목록이면 검색 대상 없음
#       각 Field의 description은 LLM이 읽는 설명이므로 친절하게 쓴다.
#
# (b) @tool(args_schema=SearchArgs) 데코레이터를 붙여 search_chunks 함수를 만든다.
#       def search_chunks(query: str, k: int = 3, doc_ids: list[str] | None = None) -> str
#     - docstring이 가장 중요하다. LLM은 이름·docstring·입력 스키마를 보고 도구를 고른다.
#       "언제 쓰고 언제 쓰지 않는지"를 적는다.
#       (자료 내용을 묻는 질문에 쓴다 / 문서 목록이나 원문이 필요하면 쓰지 않는다)
#     - 동작 순서
#         1) doc_ids가 빈 목록이면 "검색 대상 문서가 없습니다."를 반환한다. (임베딩 호출 X)
#         2) embeddings.embed_query(query)로 질문을 벡터로 바꾼다.
#         3) where 조건을 만든다.
#              doc_ids가 None이면 None, 목록이면 {"doc_id": {"$in": doc_ids}}
#         4) collection.query(query_embeddings=[벡터], n_results=k, where=where,
#                             include=["documents", "metadatas", "distances"])
#         5) 결과 chunk마다 "[doc_id | chunk_id | 거리 0.123] 본문" 한 줄을 만들고
#            줄바꿈으로 이어 붙여 반환한다.
#            (res["documents"][0], res["metadatas"][0], res["distances"][0]를 zip으로 묶는다)
class SearchArgs(BaseModel):
      query: str = Field(description="검색할 질문 (빈 문자열 불가)", min_length=1)
      k: int = Field(description="가져올 chunk 수 (1~30)", default=3, ge=1, le=30)
      doc_ids: list[str] | None = Field(description="검색할 문서 doc_id 목록. 생략(None)하면 전체 문서, 빈 목록이면 검색 대상 없음", default=None)

@tool(args_schema=SearchArgs)
def search_chunks(query: str, k: int = 3, doc_ids: list[str] | None = None) -> str:
      """문서 내용에 근거해 답해야 할 때, 질문과 의미가 가까운 문서 조각(chunk)을 검색한다.

      문서에 적힌 사실을 묻는 질문이면 추측해서 답하지 말고 먼저 이 도구로 근거를 찾는다.

      Args:
      query: 찾고 싶은 내용을 담은 자연어 질문. 키워드 나열보다 완전한 문장이 좋다.
      doc_ids: 검색할 문서 ID 목록. 특정 문서 안에서만 찾을 때 지정하고,
            전체 문서에서 찾으려면 생략한다(None).
      k: 가져올 조각 개수.

      Returns:
      "[doc_id | chunk_id | 거리 0.123] 본문" 형식의 줄들.
      거리가 작을수록 질문과 관련이 깊다.
      "검색 대상 문서가 없습니다."가 나오면 검색할 문서가 지정되지 않은 것이다.
      """
      if doc_ids == []:
            return "검색 대상 문서가 없습니다."

      vec = embeddings.embed_query(query)

      where = None if doc_ids is None else {"doc_id": {"$in": doc_ids}}

      result_chuck = collection.query(query_embeddings=[vec], n_results=k, where=where,
                                      include=["documents", "metadatas", "distances"])

      lines = []
      for doc, meta, dist in zip(result_chuck["documents"][0],
                              result_chuck["metadatas"][0],
                              result_chuck["distances"][0]):
            lines.append(f"[{meta['doc_id']} | {meta['chunk_id']} | 거리 {dist:.3f}] {doc}")

      return "\n".join(lines)

# ══════════════════════════════════════════════════════
# 6단계. 도구 ② find_documents (Data Catalog 검색)
# ══════════════════════════════════════════════════════
# (a) 입력 검증 클래스 FindArgs(BaseModel): keyword (str, 1글자 이상)
#
# (b) @tool(args_schema=FindArgs)로 find_documents(keyword: str) -> str 을 만든다.
#     - docstring: 제목·권역·시대·유형·형식에 keyword가 들어 있는 문서를 최대 5건 찾는다.
#                  어떤 문서가 있는지 알아볼 때 쓰고, 문서 내용을 묻는 질문에는 쓰지 않는다.
#     - 동작 순서
#         1) catalog[SEARCH_COLUMNS]의 각 열에서 keyword가 들어 있는지 검사한다.
#            (col.str.contains(keyword, regex=False, na=False))
#            열 중 하나라도 True면 그 행을 고른다. (.apply(...).any(axis=1))
#         2) 고른 행의 앞 5건만 가져온다. (.head(5))
#         3) 결과가 비었으면 "'keyword'에 맞는 문서가 없습니다."를 반환한다.
#         4) 아니면 한 문서를 한 줄로 "doc_id | title | format | object_uri" 형태로 만들어
#            줄바꿈으로 이어 붙여 반환한다. (itertuples() 사용)
class FindArgs(BaseModel):
      keyword: str = Field(description="찾을 글자 (빈 문자열 불가)", min_length=1)

@tool(args_schema=FindArgs)
def find_documents(keyword: str) -> str:
      """제목·권역·시대·유형·형식에 keyword가 들어 있는 문서를 최대 5건 찾는다.
      어떤 문서가 있는지 알아볼 때 쓰고, 문서 내용을 묻는 질문에는 쓰지 않는다."""
      mask = catalog[SEARCH_COLUMNS].apply(lambda col: col.str.contains(keyword, regex=False, na=False)).any(axis=1)  # 열 중 하나라도 포함하면 True

      rows = catalog[mask].head(5)

      if rows.empty:
            return f"'{keyword}'에 맞는 문서가 없습니다."
      
      return "\n".join(f"{r.doc_id} | {r.title} | {r.format} | {r.object_uri}" for r in rows.itertuples())  # 문서 한 건을 한 줄로

# ══════════════════════════════════════════════════════
# 7단계. 도구 ③ open_original (Object Store 원본 열기)
# ══════════════════════════════════════════════════════
# @tool 데코레이터로 open_original(doc_id: str) -> str 을 만든다.
#     - docstring: doc_id 문서의 원본을 연다. 텍스트 원본은 앞 800자를 돌려준다.
#                  원문을 직접 확인해야 할 때 쓰고, 검색 결과만으로 답할 수 있으면 쓰지 않는다.
#     - 동작 순서
#         1) catalog에서 doc_id가 같은 행을 찾는다.
#         2) 행이 없으면 "doc_id '...'가 카탈로그에 없습니다."를 반환한다.
#         3) 행의 object_uri를 get_object로 실제 경로로 바꾼다.
#         4) 파일 확장자(path.suffix)가 ".md" 또는 ".csv"이면
#            path.read_text(encoding="utf-8-sig")[:800]을 반환한다.
#         5) 그 외(사진·음성·PDF)는 "파일이름: 텍스트가 아닌 원본 파일입니다 (N bytes)"를
#            반환한다. (path.name, path.stat().st_size)
@tool
def open_original(doc_id: str) -> str:
      """doc_id 문서의 원본을 연다. 텍스트 원본은 앞 800자를 돌려준다.
      원문을 직접 확인해야 할 때 쓰고, 검색 결과만으로 답할 수 있으면 쓰지 않는다."""
      row = catalog[catalog["doc_id"] == doc_id]

      if row.empty:
            return f"doc_id: {doc_id}가 카탈로그에 없습니다."

      path = get_object(row.iloc[0]["object_uri"])

      if path.suffix.lower() in (".md", ".csv"):
            return path.read_text(encoding="utf-8-sig")[:800]

      return f"{path.name}: 텍스트가 아닌 원본 파일입니다. ({path.stat().st_size} bytes)"

# ══════════════════════════════════════════════════════
# 8단계. 최종 답 형식
# ══════════════════════════════════════════════════════
# Answer(BaseModel) 클래스를 만든다.
#     answer  : str        질문에 대한 답
#     doc_ids : list[str]  답의 근거로 쓴 문서의 doc_id 목록
# 각 필드의 description은 LLM이 필드를 채울 때 읽는 설명이다.
class Answer(BaseModel):
      answer: str = Field(description="질문에 대한 답")
      doc_ids: list[str] = Field(description="답의 근거로 쓴 문서의 doc_id 목록")

# ══════════════════════════════════════════════════════
# 9단계. LLM과 Agent 만들기
# ══════════════════════════════════════════════════════
# (a) llm = ChatOpenAI(model="사용할 모델 이름", use_responses_api=True)
#
# (b) agent = create_agent(
#         model=...,            # 위에서 만든 llm
#         tools=[...],          # 도구 3개 리스트
#         system_prompt=...,    # 2단계의 SYSTEM_PROMPT
#         response_format=...,  # 8단계의 Answer
#     )
#
# 변수 이름은 반드시 `agent`로 한다. (langgraph.json이 이 이름을 찾는다)
# 질문을 실행하는 코드(agent.invoke)는 여기에 쓰지 않는다. Studio에서 실행한다.
llm = ChatOpenAI(model="gpt-6-luna", use_responses_api=True)

agent = create_agent(
      model=llm,
      tools=[search_chunks, find_documents, open_original],
      system_prompt=SYSTEM_PROMPT,
      response_format=Answer
)