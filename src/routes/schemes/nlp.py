from pydantic import BaseModel, Field


class PushRequest(BaseModel):
    do_reset: int = Field(default=0, ge=0, le=1)


class SearchRequest(BaseModel):
    text: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)


class AnswerRequest(SearchRequest):
    include_prompt: bool = False
