from pydantic import BaseModel, ConfigDict


class CustomModel(BaseModel):
    """프로젝트 전역 Pydantic 베이스 모델.

    모든 요청/응답 스키마는 이 모델을 상속한다. 직렬화 커스터마이징이 필요하면
    `@field_serializer` 를 사용한다(deprecated된 `json_encoders` 는 사용하지 않는다).
    """

    model_config = ConfigDict(from_attributes=True)
