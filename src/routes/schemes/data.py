from typing import Optional

from pydantic import BaseModel, Field, model_validator


class ProcessRequest(BaseModel):
    file_id: Optional[str] = None
    # Defaults chosen with evaluation/run.py
    chunk_size: int = Field(default=250, ge=50, le=8000)
    overlap_size: int = Field(default=0, ge=0)
    do_reset: int = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def check_overlap(self):
        if self.overlap_size >= self.chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")
        return self
