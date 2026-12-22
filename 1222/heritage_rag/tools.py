"""저장소 3개에 연결된 Agent 도구 3개와 답 형식, 시스템 프롬프트."""
from langchain_core.tools import tool  # 함수를 도구로 바꾸는 데코레이터
from pydantic import BaseModel, Field  # 도구 입력과 답의 형식을 정하는 클래스

from .basic_rag import vector_search  # 벡터 검색 함수
from .stores import catalog, get_object  # 카탈로그 표와 원본 경로 함수

SEARCH_COLUMNS = ["title", "region", "era", "type", "format"]  # find_documents가 글자를 찾는 카탈로그 열
SYSTEM_PROMPT = (  # Agent의 역할과 도구 사용 규칙
    "당신은 문화유산·박물관 해설 도우미이다. "
    "자료 내용을 묻는 질문에는 먼저 search_chunks로 근거 chunk를 찾는다. "
    "문서 목록은 find_documents로, 원문은 open_original로 확인한다. "
    "도구 결과에 없는 내용은 추측하지 않고 자료에 없다고 답한다. "
    "답의 근거로 쓴 문서의 doc_id를 doc_ids에 담는다."
)


class Answer(BaseModel):  # 최종 답의 형식
    answer: str = Field(description="질문에 대한 답")  # 답 문장
    doc_ids: list[str] = Field(description="답의 근거로 쓴 문서의 doc_id 목록")  # 근거 문서 목록


class SearchArgs(BaseModel):  # search_chunks 입력 검증
    query: str = Field(min_length=1, description="검색할 질문 (빈 문자열 불가)")  # 빈 질문은 거부
    k: int = Field(default=3, ge=1, le=30, description="가져올 chunk 수 (1~30)")  # 범위 밖 k는 거부
    doc_ids: list[str] | None = Field(default=None, description="검색할 문서 doc_id 목록. 생략(None)하면 전체 문서, 빈 목록이면 검색 대상 없음")  # None과 []는 다르다


@tool(args_schema=SearchArgs)  # 입력 검증 클래스를 붙여 도구로 등록
def search_chunks(query: str, k: int = 3, doc_ids: list[str] | None = None) -> str:  # 벡터 검색 도구 (doc_ids로 범위 제한)
    """질문과 뜻이 가까운 chunk를 Vector Database에서 k개 찾는다. doc_ids를 주면 그 문서 안에서만 찾는다.
    자료 내용을 묻는 질문에 쓴다. 문서 목록이나 원문이 필요할 때는 쓰지 않는다."""
    if doc_ids is not None and len(doc_ids) == 0:  # 빈 목록이면 검색 대상이 없다
        return "검색 대상 문서가 없습니다."  # 임베딩을 호출하지 않고 빈 결과를 돌려준다
    results = vector_search(query, k, doc_ids)  # 상위 k개 검색
    return "\n".join(f"[{r['doc_id']} | {r['chunk_id']} | 거리 {r['distance']:.3f}] {r['text']}" for r in results)  # 출처 표시와 본문을 한 줄로


class FindArgs(BaseModel):  # find_documents 입력 검증
    keyword: str = Field(min_length=1, description="찾을 글자 (빈 문자열 불가)")  # 빈 키워드는 거부


@tool(args_schema=FindArgs)  # 입력 검증 클래스를 붙여 도구로 등록
def find_documents(keyword: str) -> str:  # Data Catalog 검색 도구
    """카탈로그에서 제목·권역·시대·유형·형식에 keyword가 들어 있는 문서를 최대 5건 찾는다.
    어떤 문서가 있는지 알아볼 때 쓴다. 문서 내용을 묻는 질문에는 쓰지 않는다."""
    mask = catalog[SEARCH_COLUMNS].apply(lambda col: col.str.contains(keyword, regex=False, na=False)).any(axis=1)  # 열 중 하나라도 포함하면 True
    rows = catalog[mask].head(5)  # 앞의 5건만
    if rows.empty:  # 맞는 문서가 없으면 (정상적인 빈 결과)
        return f"'{keyword}'에 맞는 문서가 없습니다."  # 없다고 알려 준다
    return "\n".join(f"{r.doc_id} | {r.title} | {r.format} | {r.object_uri}" for r in rows.itertuples())  # 문서 한 건을 한 줄로


@tool  # 함수를 도구로 등록
def open_original(doc_id: str) -> str:  # Object Store 원본 열기 도구
    """doc_id 문서의 원본을 Object Store에서 연다. 텍스트 원본은 앞 800자를 돌려준다.
    원문을 직접 확인해야 할 때 쓴다. 검색 결과만으로 답할 수 있으면 쓰지 않는다."""
    row = catalog[catalog["doc_id"] == doc_id]  # 카탈로그에서 doc_id 행 찾기
    if row.empty:  # 없는 doc_id면 (정상적인 빈 결과)
        return f"doc_id '{doc_id}'가 카탈로그에 없습니다."  # 없다고 알려 준다
    path = get_object(row.iloc[0]["object_uri"])  # object_uri를 실제 경로로 바꾼다
    if path.suffix in (".md", ".csv"):  # 텍스트 원본이면
        return path.read_text(encoding="utf-8-sig")[:800]  # 앞 800자를 읽어 반환 (파일이 없으면 FileNotFoundError)
    return f"{path.name}: 텍스트가 아닌 원본 파일입니다 ({path.stat().st_size} bytes)"  # 사진·음성·PDF는 파일 정보만
