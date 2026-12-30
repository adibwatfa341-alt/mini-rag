"""
Measures retrieval: is the evidence for each question inside the retrieved chunks?

    cd src && python -m evaluation.run

It uses the embedding model from the settings and an exact in-memory cosine search,
which ranks chunks the same way as PGVector without an index. No database is needed.

Every document is measured in two layouts: "paragraphs" (one paragraph per line, like a
clean text file) and "pdf lines" (a line break every 70 characters and no empty lines,
which is how text comes out of a PDF).

"budget" is the fair number when chunk sizes differ: the share of questions whose
evidence is inside the first 1500 retrieved characters, whatever the number of chunks.
"""
import argparse
import json
import textwrap
from pathlib import Path

import numpy as np

from stores.llm.LLMEnums import DocumentTypeEnum
from utils.text_splitter import split_text

DATA = Path(__file__).parent / "data"
TOP_K = (1, 3, 5)
BUDGET = 1500


def course_splitter(text: str, chunk_size: int, overlap_size: int = 0):
    """The line-based splitter of the original course, kept only as the baseline."""
    chunks, current = [], ""
    for line in [l.strip() for l in text.split("\n") if len(l.strip()) > 1]:
        current += line + "\n"
        if len(current) >= chunk_size:
            chunks.append(current.strip())
            current = ""
    if current:
        chunks.append(current.strip())
    return chunks


CONFIGS = [
    ("course splitter, 100", course_splitter, 100, 0),
    ("course splitter, 500", course_splitter, 500, 0),
    ("sentences, 150/0", split_text, 150, 0),
    ("sentences, 250/0", split_text, 250, 0),
    ("sentences, 250/80", split_text, 250, 80),
    ("sentences, 350/100", split_text, 350, 100),
    ("sentences, 500/0", split_text, 500, 0),
    ("sentences, 500/100", split_text, 500, 100),
    ("sentences, 800/150", split_text, 800, 150),
]


def as_pdf_lines(text: str) -> str:
    return "\n".join(
        line for paragraph in text.split("\n") if paragraph.strip()
        for line in textwrap.wrap(paragraph, 70)
    )


LAYOUTS = {"paragraphs": lambda text: text, "pdf lines": as_pdf_lines}


def normalize(text: str) -> str:
    return " ".join(text.split())


def embed(client, texts, document_type):
    vectors = np.array(client.embed_text(texts, document_type=document_type.value))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def evaluate(client, documents, questions, question_vectors, splitter, chunk_size, overlap_size):
    chunks = [
        (name, normalize(chunk))
        for name, text in documents.items()
        for chunk in splitter(text, chunk_size, overlap_size)
    ]
    chunk_vectors = embed(client, [text for _, text in chunks], DocumentTypeEnum.DOCUMENT)
    order = np.argsort(-(question_vectors @ chunk_vectors.T), axis=1, kind="stable")

    ranks, in_budget = [], []
    for question, ranking in zip(questions, order):
        evidence = normalize(question["evidence"])
        rank, used, found = None, 0, False
        for position, index in enumerate(ranking, start=1):
            name, text = chunks[index]
            hit = name == question["doc"] and evidence in text
            if hit and rank is None:
                rank = position
                found = used + text.index(evidence) + len(evidence) <= BUDGET
            used += len(text)
        ranks.append(rank)
        in_budget.append(found)

    return {
        "chunks": len(chunks),
        "avg_chars": round(sum(len(t) for _, t in chunks) / len(chunks)),
        **{f"hit@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in TOP_K},
        "mrr": float(np.mean([1 / r if r else 0 for r in ranks])),
        "budget": float(np.mean(in_budget)),
        "ranks": ranks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="write the full results to this JSON file")
    args = parser.parse_args()

    from helpers.config import get_settings
    from stores.llm.LLMProviderFactory import LLMProviderFactory

    settings = get_settings()
    client = LLMProviderFactory(settings).create(settings.EMBEDDING_BACKEND)
    client.set_embedding_model(settings.EMBEDDING_MODEL_ID, settings.EMBEDDING_MODEL_SIZE)

    documents = {p.name: p.read_text(encoding="utf-8") for p in sorted(DATA.glob("*.txt"))}
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    for question in questions:
        if normalize(question["evidence"]) not in normalize(documents[question["doc"]]):
            raise ValueError(f"Evidence not in {question['doc']}: {question['evidence']}")
    question_vectors = embed(client, [q["q"] for q in questions], DocumentTypeEnum.QUERY)

    print(f"model: {settings.EMBEDDING_MODEL_ID}")
    print(f"{len(documents)} documents, {len(questions)} questions\n")
    results = {}
    for layout, transform in LAYOUTS.items():
        layout_documents = {name: transform(text) for name, text in documents.items()}
        print(f"Layout: {layout}\n")
        print("| Splitter (size/overlap) | Chunks | Avg chars | Hit@1 | Hit@3 | Hit@5 | MRR | Budget |")
        print("|---|---|---|---|---|---|---|---|")

        for name, splitter, chunk_size, overlap_size in CONFIGS:
            r = evaluate(client, layout_documents, questions, question_vectors,
                         splitter, chunk_size, overlap_size)
            results[f"{layout} | {name}"] = r
            print(f"| {name} | {r['chunks']} | {r['avg_chars']} | {r['hit@1']:.0%} | {r['hit@3']:.0%} "
                  f"| {r['hit@5']:.0%} | {r['mrr']:.2f} | {r['budget']:.0%} |", flush=True)
        print()

    if args.output:
        payload = {"model": settings.EMBEDDING_MODEL_ID, "questions": len(questions), "results": results}
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
