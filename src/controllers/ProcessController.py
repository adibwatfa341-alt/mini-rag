import codecs
import os
from dataclasses import dataclass, field
from typing import List, Optional

import fitz

from models import ProcessingEnum
from utils.text_splitter import split_text
from .BaseController import BaseController
from .ProjectController import ProjectController


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


class ProcessController(BaseController):

    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1].lower()

    def get_file_content(self, file_id: str) -> Optional[List[Document]]:
        """The file as a list of pages. A text file is one page without a number."""

        file_ext = self.get_file_extension(file_id=file_id)
        file_path = os.path.join(self.project_path, file_id)

        if not os.path.exists(file_path):
            return None

        if file_ext == ProcessingEnum.TXT.value:
            with open(file_path, "rb") as f:
                return [Document(page_content=self.clean_text(self.decode_text(f.read())))]

        if file_ext == ProcessingEnum.PDF.value:
            with fitz.open(file_path) as pdf:
                return [
                    Document(page_content=self.clean_text(page.get_text()), metadata={"page": number})
                    for number, page in enumerate(pdf, start=1)
                ]

        return None

    @staticmethod
    def decode_text(data: bytes) -> str:
        """UTF-8, UTF-16 with a BOM, or else Windows-1256, the old Arabic Windows encoding."""

        if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return data.decode("utf-16")
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            # A few damaged bytes in a UTF-8 file: only those are lost. In a Windows-1256
            # file almost no letter is valid UTF-8.
            text = data.decode("utf-8-sig", errors="replace")
            damaged = text.count("\ufffd")
            letters = sum(c > "\x7f" for c in text) - damaged
            return text if letters > damaged else data.decode("cp1256")

    @staticmethod
    def clean_text(text: str) -> str:
        # Postgres does not accept NUL characters in text
        return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    def process_file_content(self, file_content: List[Document], source: str,
                             chunk_size: int, overlap_size: int) -> List[Document]:
        """Split page by page, so every chunk keeps its file name and exact page number."""

        return [
            Document(page_content=chunk, metadata={"source": source, **page.metadata})
            for page in file_content
            for chunk in split_text(page.page_content, chunk_size=chunk_size, overlap_size=overlap_size)
        ]
