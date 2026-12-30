from typing import Optional

from pydantic import BaseModel, Field, model_validator

from helpers.config import get_settings


class ProcessRequest(BaseModel):
    file_id: Optional[str] = None
    # Defaults chosen with evaluation/run.py
    chunk_size: int = Field(default=250, ge=50)
    overlap_size: int = Field(default=0, ge=0)
    do_reset: int = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def check_sizes(self):
        # The model clients cut longer texts, so the end of the chunk would be lost
        longest = get_settings().INPUT_DEFAULT_MAX_CHARACTERS
        if self.chunk_size > longest:
            raise ValueError(f"chunk_size must be at most {longest} (INPUT_DEFAULT_MAX_CHARACTERS)")
        if self.overlap_size >= self.chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")
        return self
