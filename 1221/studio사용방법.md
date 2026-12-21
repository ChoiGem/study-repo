# LangSmith Studio 사용 방법 (노트북 → .py → Studio)

노트북(.ipynb)에 있는 Agent를 .py 파일로 옮기고, 로컬에서 LangSmith Studio로 열어 보는 방법을 정리한 문서이다.

## 전체 흐름

1. 노트북에서 Agent 정의 부분만 `.py`로 옮긴다.
2. `langgraph.json`을 만든다.
3. `langgraph-cli`가 설치되었는지 확인하고, 없다면 설치한다.
4. `langgraph dev`로 로컬 서버를 띄운다.
5. 브라우저의 Studio에서 질문을 보내고 실행 과정을 본다.

## 1. 노트북 코드를 .py로 옮기기

이 프로젝트는 [실습4]의 Agent를 [agent.py](agent.py)로 옮겼다.

- 옮길 것: 설정, 저장소 연결, 도구, `Answer`(답 형식), `create_agent(...)`로 만든 `agent`
- 뺄 것: `agent.invoke(...)`로 질문을 실행하는 셀, 결과 출력(`print`, `display`), 비교 표 같은 데모 셀
  - Studio는 모듈을 import해서 그래프 객체만 가져다 쓰므로, import 시점에 질문이 실행되면 안 된다.
- `create_agent`가 돌려주는 값은 컴파일된 LangGraph 그래프이다. 그래서 그대로 Studio에 연결할 수 있다.
- 경로는 `Path(__file__).resolve().parent` 기준으로 잡는다. 어느 폴더에서 서버를 띄워도 `data/heritage`를 찾는다.
- `.env`는 `load_dotenv(BASE_DIR / ".env")`처럼 경로를 지정해서 읽는다.

## 2. langgraph.json 만들기

`langgraph.json`은 CLI가 Agent를 찾는 설정 파일이다. 이 파일이 없으면 `langgraph dev`를 쓸 수 없다. 프로젝트 폴더에 만든다.

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./agent.py:agent"
  },
  "env": "./.env"
}
```

| 키 | 뜻 |
|---|---|
| `dependencies` | 의존성 위치. `"."`은 현재 폴더이다. |
| `graphs` | `"그래프 이름": "파일 경로:변수 이름"` 형식. 뒤쪽 `:agent`는 `agent.py` 안의 변수 이름이다. |
| `env` | 환경 변수 파일(`.env`) 경로. 선택 사항이다. |

- `langgraph dev`는 기본으로 현재 폴더의 `langgraph.json`을 읽는다. 다른 위치의 파일을 쓰려면 `-c, --config FILE`로 지정한다.
- 설정 파일은 그래프가 들어 있는 Python 파일과 같은 폴더이거나 그보다 위 폴더에 있어야 한다.

## 3. langgraph-cli 설치 확인 및 설치

Python 3.11 이상이 필요하다. `inmem` 추가 옵션이 있어야 `langgraph dev`가 동작한다.

먼저 설치되었는지 확인한다.

```bash
python --version        # 3.11 이상인지 확인
langgraph --version     # CLI가 설치되었는지 확인
pip show langgraph-api  # inmem 옵션(langgraph-api)까지 설치되었는지 확인
```

- `langgraph --version`이 동작해도 `langgraph-api`가 없으면 `langgraph dev`는 "Required package 'langgraph-api' is not installed" 오류로 실패한다.
- 세 가지가 모두 확인되면 다음 단계로 간다.

없다면 설치한다.

```bash
pip install -U "langgraph-cli[inmem]"
```

- Python이 3.11 미만이면 설치되지 않는다. 이 경우 `uv`로 가상환경을 만들어 쓴다.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/langgraph.exe dev
```

## 4. 로컬 서버 실행

`langgraph.json`이 있는 폴더에서 실행한다.

```bash
langgraph dev
```

실행하면 다음과 비슷한 주소가 출력되고, 브라우저에 Studio가 자동으로 열린다.

```
- API:       http://127.0.0.1:2024
- Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- API Docs:  http://127.0.0.1:2024/docs
```

- `langgraph dev`는 개발·테스트용 인메모리 서버이다. Docker가 필요 없고, 코드를 고치면 자동으로 다시 불러온다(hot reload).
- Studio 로그인과 trace 기록에는 LangSmith API 키가 필요하다. 이 프로젝트는 `.env`의 `LANGSMITH_API_KEY`를 쓴다.

### 자주 쓰는 옵션

| 옵션 | 기본값 | 뜻 |
|---|---|---|
| `-c, --config FILE` | `langgraph.json` | 설정 파일 경로 |
| `--port INTEGER` | `2024` | 서버 포트 |
| `--no-browser` | | 브라우저를 자동으로 열지 않는다. |
| `--no-reload` | | 자동 다시 불러오기를 끈다. |
| `--tunnel` | `False` | Cloudflare 터널로 공개 주소를 만든다. Safari 등 브라우저나 네트워크가 localhost 연결을 막을 때 쓴다. |

## 5. Studio에서 실행해 보기

1. 왼쪽 위에서 그래프 이름(`agent`)이 선택돼 있는지 확인한다.
2. 입력(Input)의 `messages`에 사용자 메시지를 넣는다. 예: `{"role": "user", "content": "사비궁의 정전인 천정전은 어떤 백제의 장소에서 이름을 따왔나요?"}`
3. Submit을 누르면 모델 호출과 도구 호출이 단계별로 표시된다.
4. 각 단계를 눌러 도구 인자, 도구 결과, 최종 답(`structured_response`)을 확인한다.

## 문제가 생길 때

- `langgraph.json`을 못 찾는다는 오류: 파일이 있는 폴더에서 실행했는지, 또는 `-c`로 경로를 줬는지 확인한다.
- `agent.py` import 오류: 먼저 `python -c "import agent"`로 단독 실행해 본다. API 키나 데이터 경로 문제가 대부분이다.
- Studio가 localhost에 연결되지 않는다: `langgraph dev --tunnel`로 실행한다.

## 출처

- LangSmith Studio 가이드 (Python, LangGraph): https://docs.langchain.com/oss/python/langgraph/studio
- LangSmith Studio 가이드 (Python, LangChain): https://docs.langchain.com/oss/python/langchain/studio
  - CLI 설치(`pip install -U "langgraph-cli[inmem]"`), `langgraph.json` 예시, `create_agent`가 컴파일된 그래프를 돌려준다는 설명
- LangGraph CLI 레퍼런스 (`dev` 명령, 옵션 표, 설정 파일 키): https://docs.langchain.com/langsmith/cli
- 로컬 서버 실행 (출력 예시, Studio 주소): https://docs.langchain.com/oss/python/langgraph/local-server
- 로컬 개발 & 테스트 (`langgraph dev` 특징): https://docs.langchain.com/langsmith/local-dev-testing
- 앱 구조와 설정 파일 위치: https://docs.langchain.com/langsmith/application-structure
- 설정 파일 위치 규칙 (requirements.txt 기반 설정): https://docs.langchain.com/langsmith/setup-app-requirements-txt
