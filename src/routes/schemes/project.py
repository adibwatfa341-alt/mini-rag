from typing import Annotated

from fastapi import Path

# The column is a 32-bit integer, and the id is part of the vector table name
ProjectId = Annotated[int, Path(ge=1, le=2147483647)]
