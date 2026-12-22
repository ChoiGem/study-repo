"""저장소 3개(Vector Database, Data Catalog, Object Store)에 연결하고 카탈로그 필터를 제공한다."""
from pathlib import Path  # 파일 경로를 다루는 클래스

import chromadb  # Vector Database(Chroma) 클라이언트
import pandas as pd  # 카탈로그 표를 읽고 찾는 라이브러리
from dotenv import load_dotenv  # .env 파일을 환경 변수로 읽는 함수
from langchain_openai import OpenAIEmbeddings  # 질문 임베딩 클래스

# 데이터 위치와 이름은 여기에 모은다. 내 데이터로 바꿀 때 이 값만 고친다.
DATA_DIR = Path("data/heritage")  # 저장소 3개가 들어 있는 폴더
COLLECTION = "heritage"  # Chroma 컬렉션 이름 (Vector Database)
CATALOG_PATH = DATA_DIR / "catalog.csv"  # Data Catalog 파일
OBJECT_DIR = DATA_DIR / "object_store"  # Object Store 폴더
EMBED_MODEL = "text-embedding-3-small"  # 저장소를 만들 때와 같은 임베딩 모델
FILTER_COLUMNS = ["region", "era", "type", "format"]  # 조건 필터에 쓰는 카탈로그 열

load_dotenv()  # .env의 API 키를 환경 변수로 등록
embeddings = OpenAIEmbeddings(model=EMBED_MODEL)  # 질문을 벡터로 바꾸는 모델
collection = chromadb.PersistentClient(path=str(DATA_DIR / "chroma_db")).get_collection(COLLECTION)  # chunk 컬렉션 열기
catalog = pd.read_csv(CATALOG_PATH)  # 문서 목록 표 읽기


def select_doc_ids(conditions: dict) -> list[str]:  # 조건에 맞는 doc_id 목록을 구하는 함수
    mask = pd.Series(True, index=catalog.index)  # 처음에는 모든 행을 True로
    for col, value in conditions.items():  # 조건마다
        if col not in FILTER_COLUMNS:  # 필터에 쓰는 열이 아니면
            raise ValueError(f"필터에 쓸 수 없는 열: {col} (가능: {FILTER_COLUMNS})")  # 잘못된 입력이므로 오류
        mask &= catalog[col] == value  # 그 열이 값과 같은 행만 남긴다
    return catalog.loc[mask, "doc_id"].tolist()  # 남은 행의 doc_id를 리스트로


def get_object(uri: str) -> Path:  # object:// 주소를 Object Store 안의 실제 경로로 바꾸는 함수
    if not uri.startswith("object://"):  # 주소 접두사가 맞지 않으면
        raise ValueError(f"object:// 주소가 아닙니다: {uri}")  # 잘못된 입력이므로 오류
    root = OBJECT_DIR.resolve()  # Object Store 폴더의 절대 경로
    path = (root / uri.removeprefix("object://")).resolve()  # 접두사를 떼고 붙인 뒤 ..을 풀어 절대 경로로
    if not path.is_relative_to(root):  # 풀어 낸 경로가 Object Store 폴더 밖이면
        raise ValueError(f"Object Store 밖의 경로입니다: {uri}")  # 폴더 밖 접근을 막는다
    return path  # 안전한 경로 반환
