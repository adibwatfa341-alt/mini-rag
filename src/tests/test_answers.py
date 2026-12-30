from types import SimpleNamespace

import fitz
import pytest

from controllers import DataController, NLPController, ProcessController
from controllers.NLPController import get_cited_numbers
from models.db_schemes import RetrievedDocument
from stores.llm.LLMEnums import OpenAIEnums
from stores.llm.LLMInterface import GeneratedText
from stores.llm.templates.template_parser import TemplateParser


@pytest.fixture(autouse=True)
def postgres_settings(monkeypatch):
    for name in ("USERNAME", "PASSWORD", "HOST", "MAIN_DATABASE"):
        monkeypatch.setenv(f"POSTGRES_{name}", "x")
    monkeypatch.setenv("POSTGRES_PORT", "1")


@pytest.mark.parametrize("answer,numbers", [
    ("Open at six [1].", {1}), ("Both [1, 3] and [2]", {1, 2, 3}),
    ("نعم [١، ٣]", {1, 3}), ("No source [x] at all", set()),
])
def test_citation_numbers(answer, numbers):
    assert get_cited_numbers(answer) == numbers


class FakeVectorDB:
    default_vector_size = 3

    def __init__(self, documents):
        self.documents = documents

    async def search_by_vector(self, collection_name, vector, limit):
        return self.documents[:limit]


class FakeGenerator:
    enums = OpenAIEnums

    def __init__(self, answer):
        self.answer = answer

    def process_text(self, text):
        return text

    def construct_prompt(self, prompt, role):
        return {"role": role, "content": prompt}

    def generate_text(self, prompt, chat_history):
        self.prompt = prompt
        return GeneratedText(self.answer, is_cut=False)


def controller(documents, answer="It is four [2].", language="en"):
    return NLPController(
        FakeVectorDB(documents), FakeGenerator(answer),
        SimpleNamespace(embed_text=lambda text, document_type: [[1, 0, 0]]),
        TemplateParser(language=language),
    )


DOCUMENTS = [
    RetrievedDocument(chunk_id=7, text="three", score=0.9, metadata={"source": "a.txt"}),
    RetrievedDocument(chunk_id=8, text="four", score=0.8, metadata={"source": "b.pdf", "page": 12}),
]


async def test_answer_links_citations_to_file_and_page():
    c = controller(DOCUMENTS)
    answer, sources, prompt = await c.answer_rag_question(SimpleNamespace(project_id=1), "how many?")
    assert answer == ("It is four [2].", False)
    assert [(s["source"], s["page"], s["cited"]) for s in sources] == [("a.txt", None, False), ("b.pdf", 12, True)]
    assert "b.pdf, page 12" in prompt and "[2]" in prompt


async def test_arabic_prompt_has_the_page():
    c = controller(DOCUMENTS, language="ar")
    _, _, prompt = await c.answer_rag_question(SimpleNamespace(project_id=1), "كم؟")
    assert "b.pdf، صفحة 12" in prompt


async def test_no_documents_means_no_answer():
    assert await controller([]).answer_rag_question(SimpleNamespace(project_id=1), "?") == (None, [], None)


def test_pdf_chunks_keep_their_page(tmp_path):
    pdf = fitz.open()
    for text in ("First page text.", "Second page text."):
        pdf.new_page().insert_text((72, 72), text)
    pdf.save(tmp_path / "x.PDF")

    c = ProcessController.__new__(ProcessController)
    c.project_path = str(tmp_path)
    chunks = c.process_file_content(c.get_file_content("x.PDF"), "book.pdf", 200, 0)
    assert [(k.page_content, k.metadata) for k in chunks] == [
        ("First page text.", {"source": "book.pdf", "page": 1}),
        ("Second page text.", {"source": "book.pdf", "page": 2}),
    ]
    assert c.get_file_content("missing.txt") is None


@pytest.mark.parametrize("name,kind,valid", [
    ("a.txt", "text/plain", True), ("a.PDF", "application/pdf", True),
    ("a.csv", "text/plain", False), ("a.txt", "image/png", False),
])
def test_upload_validation(name, kind, valid):
    file = SimpleNamespace(filename=name, content_type=kind, size=10)
    assert DataController().validate_uploaded_file(file)[0] is valid


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1256"])
def test_arabic_text_files_in_common_encodings(tmp_path, encoding):
    (tmp_path / "a.txt").write_bytes("مرحبا بكم\r\nفي المكتبة".encode(encoding))
    c = ProcessController.__new__(ProcessController)
    c.project_path = str(tmp_path)
    assert c.get_file_content("a.txt")[0].page_content == "مرحبا بكم\nفي المكتبة"


def test_chunk_size_cannot_pass_the_model_limit(monkeypatch):
    from pydantic import ValidationError
    from routes.schemes.data import ProcessRequest

    monkeypatch.setenv("INPUT_DEFAULT_MAX_CHARACTERS", "1000")
    assert ProcessRequest(chunk_size=1000).chunk_size == 1000
    with pytest.raises(ValidationError, match="at most 1000"):
        ProcessRequest(chunk_size=1001)


def test_a_damaged_utf8_file_keeps_its_text():
    text = "مرحبا بكم في المكتبة"
    decode = ProcessController.decode_text
    assert decode(text.encode()[:-1]) == text[:-1] + "\ufffd"
    assert decode(text.encode() + b"\x96") == text + "\ufffd"
    assert decode("فاتورة، رقم ٣؟ café".encode("cp1256", "ignore")) == "فاتورة، رقم ؟ café"


def test_long_arabic_name_fits_the_file_system():
    name = DataController().get_clean_file_name("كتاب " * 80 + ".PDF")
    assert name.startswith("كتابكتاب") and name.endswith(".PDF")
    assert len(name.encode()) <= 200
    assert DataController().get_clean_file_name("my file.txt") == "myfile.txt"


def test_two_processes_can_create_the_project_folder(tmp_path, monkeypatch):
    from controllers import ProjectController
    c = ProjectController()
    c.files_dir = str(tmp_path)
    monkeypatch.setattr("os.path.exists", lambda path: False)  # the other process was faster
    assert c.get_project_path(1) == c.get_project_path(1)
