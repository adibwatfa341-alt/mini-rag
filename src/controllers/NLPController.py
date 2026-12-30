import asyncio
import re
from typing import List

from models.db_schemes import DataChunk, Project, RetrievedDocument
from stores.llm.LLMEnums import DocumentTypeEnum
from .BaseController import BaseController

# [1] or [1, 3] or [١، ٣]
_CITATION = re.compile(r'\[(\d+(?:\s*[,،]\s*\d+)*)\]')


def get_cited_numbers(answer: str) -> set:
    return {
        int(number)
        for group in _CITATION.findall(answer)
        for number in re.split(r'\s*[,،]\s*', group)
    }


class NLPController(BaseController):

    def __init__(self, vectordb_client, generation_client,
                 embedding_client, template_parser):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser

    def create_collection_name(self, project_id: str):
        return f"collection_{self.vectordb_client.default_vector_size}_{project_id}".strip()

    async def reset_vector_db_collection(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return await self.vectordb_client.delete_collection(collection_name=collection_name)

    async def get_vector_db_collection_info(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return await self.vectordb_client.get_collection_info(collection_name=collection_name)

    async def index_into_vector_db(self, project: Project, chunks: List[DataChunk],
                                   chunks_ids: List[int],
                                   do_reset: bool = False):

        # step1: get collection name
        collection_name = self.create_collection_name(project_id=project.project_id)

        # step2: manage items
        texts = [ c.chunk_text for c in chunks ]
        metadata = [ c.chunk_metadata for c in chunks ]
        # The model clients are blocking; a thread keeps the event loop free
        vectors = await asyncio.to_thread(self.embedding_client.embed_text, text=texts,
                                          document_type=DocumentTypeEnum.DOCUMENT.value)

        if not vectors or len(vectors) != len(texts):
            return False

        # step3: create collection if not exists
        await self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        # step4: insert into vector db
        return await self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            metadata=metadata,
            vectors=vectors,
            record_ids=chunks_ids,
        )

    async def search_vector_db_collection(self, project: Project, text: str,
                                          limit: int = 10) -> List[RetrievedDocument]:

        collection_name = self.create_collection_name(project_id=project.project_id)

        vectors = await asyncio.to_thread(self.embedding_client.embed_text, text=text,
                                          document_type=DocumentTypeEnum.QUERY.value)
        if not vectors:
            return []

        return await self.vectordb_client.search_by_vector(
            collection_name=collection_name,
            vector=vectors[0],
            limit=limit
        )

    def _document_prompt(self, number: int, document: RetrievedDocument):
        source = document.metadata.get("source", "-")
        if document.metadata.get("page"):
            source += self.template_parser.get("rag", "page_label", {"page": document.metadata["page"]})

        return self.template_parser.get("rag", "document_prompt", {
            "doc_num": number,
            "source": source,
            "chunk_text": self.generation_client.process_text(document.text),
        })

    async def answer_rag_question(self, project: Project, query: str, limit: int = 10):
        """Returns (answer, sources, full_prompt); the answer is a GeneratedText, or None when there is nothing to answer from."""

        # step1: retrieve related documents
        documents = await self.search_vector_db_collection(project=project, text=query, limit=limit)

        if not documents:
            return None, [], None

        # step2: Construct LLM prompt
        chat_history = [
            self.generation_client.construct_prompt(
                prompt=self.template_parser.get("rag", "system_prompt"),
                role=self.generation_client.enums.SYSTEM.value,
            )
        ]

        documents_prompts = "\n".join(
            self._document_prompt(number, document)
            for number, document in enumerate(documents, start=1)
        )
        footer_prompt = self.template_parser.get("rag", "footer_prompt", {"query": query})
        full_prompt = "\n\n".join([documents_prompts, footer_prompt])

        # step3: Retrieve the Answer
        answer = await asyncio.to_thread(self.generation_client.generate_text,
                                         prompt=full_prompt, chat_history=chat_history)
        if not answer:
            return None, [], full_prompt

        # step4: Link the [n] citations in the answer back to the files
        cited = get_cited_numbers(answer.text)
        sources = [
            {
                "number": number,
                "cited": number in cited,
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "chunk_id": document.chunk_id,
                "score": document.score,
                "text": document.text,
            }
            for number, document in enumerate(documents, start=1)
        ]

        return answer, sources, full_prompt
