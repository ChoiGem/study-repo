"""기본 RAG: 벡터 검색으로 chunk를 찾고, 찾은 chunk만으로 LLM이 답을 만든다."""
import re  # 도구 결과에서 출처 표시를 찾는 모듈

from langchain_openai import ChatOpenAI  # OpenAI 채팅 모델 클래스

from .stores import collection, embeddings  # chunk 컬렉션과 임베딩 모델

MODEL = "gpt-6-luna"  # 답을 만드는 채팅 모델
llm = ChatOpenAI(model=MODEL, use_responses_api=True)  # 호출할 LLM


def vector_search(query: str, k: int = 3, doc_ids: list[str] | None = None) -> list[dict]:  # 뜻이 가까운 chunk k개를 찾는 함수
    if doc_ids is not None and len(doc_ids) == 0:  # 빈 목록이면 검색 대상이 없다
        return []  # Chroma를 호출하지 않고 빈 결과
    where = None if doc_ids is None else {"doc_id": {"$in": doc_ids}}  # None이면 제한 없음, 목록이면 그 문서만
    res = collection.query(query_embeddings=[embeddings.embed_query(query)], n_results=k, where=where, include=["documents", "metadatas", "distances"])  # 상위 k개 검색
    found = zip(res["documents"][0], res["metadatas"][0], res["distances"][0])  # 본문, 메타데이터, 거리를 하나씩 묶는다
    return [{"chunk_id": m["chunk_id"], "doc_id": m["doc_id"], "text": t, "distance": d} for t, m, d in found]  # chunk마다 dict 하나


def generate_answer(question: str, results: list[dict] | str) -> str:  # 검색 결과만으로 답을 만드는 함수
    context = results if isinstance(results, str) else "\n".join(f"[{r['doc_id']} | {r['chunk_id']}] {r['text']}" for r in results)  # 도구가 돌려준 글은 그대로 쓰고, dict 리스트는 chunk마다 출처와 본문 한 줄로 만든다
    prompt = f"아래 자료에서 확인되는 내용만 답한다. 자료에 없으면 '자료에 없음'이라고 답한다.\n\n자료:\n{context}\n\n질문: {question}"  # 검색 결과를 프롬프트에 붙인다
    return llm.invoke(prompt).text  # LLM을 한 번 호출해 답 글자를 받는다


def show_answer(name: str, question: str, results: list[dict]) -> None:  # 검색 결과와 LLM 답을 함께 출력하는 함수
    print(f"[{name}] {question}")  # 방식 이름과 질문
    for rank, r in enumerate(results, start=1):  # 1위부터
        print(f"  {rank}위 {r['chunk_id']} | {r['text'][:60]}".replace("\n", " "))  # chunk와 본문 앞부분
    print("  답:", generate_answer(question, results), "\n")  # 이 chunk들로 만든 답


def show_tool_answer(name: str, question: str, found: str) -> None:  # 검색 도구가 돌려준 글과 LLM 답을 함께 출력하는 함수
    print(f"[{name}] {question}")  # 도구 이름과 질문
    for source, text in re.findall(r"^\[([^\]\n]+ \| [^\]\n]+)\] (.{0,60})", found, re.M):  # 줄 앞의 출처 표시와 본문 앞부분
        print(f"  [{source}] {text}")  # chunk 하나를 한 줄로
    print("  답:", generate_answer(question, found), "\n")  # 도구 결과로 만든 답
