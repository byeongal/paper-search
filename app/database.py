from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """모든 ORM 모델이 상속하는 SQLAlchemy 선언적 베이스.

    실제 DB 연결(async engine / `AsyncSession` 세션 팩토리)은 데이터 계층을 도입할 때
    이 모듈에 추가한다.
    """
