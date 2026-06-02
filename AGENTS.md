# 컨벤션

이 레포에서 작업하는 사람과 AI 에이전트를 위한 규칙입니다. 아래 버전 이상으로 고정하세요.
예제는 이 버전을 전제로 합니다.

## 버전

| 의존성             | 최소 버전 | 비고                                          |
|--------------------|-----------|-----------------------------------------------|
| Python             | 3.11      | `StrEnum`, `X | Y` union 문법                  |
| FastAPI            | 0.115     | `Annotated[T, Depends(...)]` 사용             |
| Pydantic           | 2.7       | v1 API(`.dict()`, `json_encoders`) 제거됨      |
| SQLAlchemy         | 2.0       | async API만 사용 (`AsyncSession`)             |
| pydantic-settings  | 2.4       | Pydantic v2부터 별도 패키지                    |

## 아키텍처: 도메인별 폴더 구조

- `app/` 아래 도메인 하나당 폴더 하나. 타입별 레이아웃
- 도메인 간 import는 명시적 모듈명으로:
  `from app.users import service as user_service` — `from app.users.service import *` 금지.

## Do / Don't

- DO: dependency는 `Annotated[T, Depends(fn)]` 로 선언. DON'T: `x = Depends(fn)` 형태.
- DO: 존재/권한 검증은 `dependencies.py` 에 모아 재사용. DON'T: 라우트마다
  `if not x: raise 404` 반복.
- DO: `async def` 라우트 + async DB/HTTP 클라이언트. DON'T: `async def` 안에서 블로킹
  라이브러리(`requests`, `time.sleep`, sync DB 드라이버) 호출.
- DO: CPU 무거운 작업이나 긴 작업은 태스크 큐(Arq/Celery)로 오프로드. DON'T: 잃어버리면
  호출(page) 받을 작업을 `BackgroundTasks` 로 처리 (재시도 없고 워커와 함께 죽음).
- DO: Pydantic 모델은 `CustomModel`, ORM 모델은 `Base` 를 상속.
- DO: `@field_serializer` 사용. DON'T: deprecated된 `json_encoders`.
- DO: JWT는 `import jwt` (PyJWT). DON'T: `python-jose`.

## 에러

도메인별로 `app/exceptions.py` 의 베이스(`NotFound`, `BadRequest`, `PermissionDenied`)를
상속한다. 이들은 일관된 JSON 응답으로 자동 매핑된다. service 안에서 맨 `HTTPException` 을
던지지 말고 도메인 예외를 던질 것.

## 테스트

- `client` fixture(httpx `AsyncClient` + `ASGITransport`)를 사용한다.
- 의존성 교체는 monkeypatch가 아니라 `app.dependency_overrides` 로 한다.
- 유지보수 중단된 `async_asgi_testclient` 는 쓰지 않는다.

## 리뷰에서 잡아야 할 안티패턴

| 안티패턴 | 고치는 법 |
|---|---|
| `async def` 안의 `requests.get(...)` | `httpx.AsyncClient` 또는 `run_in_threadpool` |
| `async def` 안의 sync ORM 세션 | `AsyncSession` |
| `x = Depends(fn)` 기본 인자 형태 | `Annotated[T, Depends(fn)]` |
| `from jose import jwt` | `import jwt` (PyJWT) |
| `json_encoders={...}` | `@field_serializer` |
| `Field(ge=18, default=None)` | 필수 또는 선택, 둘 중 하나만 |
| 라우트 전체를 `except Exception` 으로 감싸기 | 구체 예외만 잡고 도메인 예외를 던질 것 |
