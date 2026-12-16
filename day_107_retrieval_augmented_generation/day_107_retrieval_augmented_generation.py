#!/usr/bin/env python3
"""
Retrieval-Augmented Generation (RAG)
Implements document chunking, feature-hashing embeddings,
cosine similarity, vector retrieval, and grounded generation.

Dependencies: Python 3 standard library only.
"""

import argparse
import hashlib
import math
import re
import sys
from dataclasses import dataclass
from typing import List, Tuple


DIMENSIONS = 128
CHUNK_SIZE = 80
CHUNK_OVERLAP = 15
TOP_K = 3
MAX_DOCUMENTS = 1000
MAX_INPUT_LENGTH = 1_000_000


@dataclass
class Document:
    document_id: str
    content: str


@dataclass
class Chunk:
    document_id: str
    chunk_id: int
    text: str
    embedding: List[float]


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


def validate_text(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")

    value = value.strip()

    if not value:
        raise ValueError(f"{field} cannot be empty.")

    if len(value) > MAX_INPUT_LENGTH:
        raise ValueError(f"{field} exceeds the maximum allowed length.")

    if "\x00" in value:
        raise ValueError(f"{field} contains invalid null characters.")

    return value


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def feature_index(token: str) -> Tuple[int, float]:
    digest = hashlib.sha256(token.encode("utf-8")).digest()

    index = int.from_bytes(digest[:8], "big") % DIMENSIONS
    sign = 1.0 if digest[8] % 2 == 0 else -1.0

    return index, sign


def normalize(vector: List[float]) -> List[float]:
    magnitude = math.sqrt(sum(value * value for value in vector))

    if magnitude == 0:
        return vector

    return [value / magnitude for value in vector]


def embed(text: str) -> List[float]:
    vector = [0.0] * DIMENSIONS

    for token in tokenize(text):
        index, sign = feature_index(token)
        vector[index] += sign

    return normalize(vector)


def cosine_similarity(
    first: List[float],
    second: List[float]
) -> float:

    if len(first) != len(second):
        raise ValueError("Embedding dimensions do not match.")

    return sum(a * b for a, b in zip(first, second))


def chunk_document(
    document: Document,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> List[Chunk]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    words = document.content.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        text = " ".join(words[start:start + chunk_size])

        if not text:
            continue

        chunks.append(
            Chunk(
                document_id=document.document_id,
                chunk_id=len(chunks),
                text=text,
                embedding=embed(text)
            )
        )

    return chunks


class VectorStore:

    def __init__(self):
        self.chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk]) -> None:
        if len(self.chunks) + len(chunks) > 100_000:
            raise ValueError("Vector store capacity exceeded.")

        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = TOP_K) -> List[RetrievalResult]:
        query = validate_text(query, "Query")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")

        query_embedding = embed(query)

        results = []

        for chunk in self.chunks:
            score = cosine_similarity(
                query_embedding,
                chunk.embedding
            )

            results.append(
                RetrievalResult(chunk=chunk, score=score)
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk.document_id,
                result.chunk.chunk_id
            )
        )

        return results[:top_k]


def generate_answer(
    query: str,
    results: List[RetrievalResult]
) -> str:

    query_terms = set(tokenize(query))

    if not results:
        return "No relevant information was found in the knowledge base."

    selected = []

    for result in results:
        if result.score <= 0:
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            result.chunk.text
        )

        scored_sentences = []

        for sentence in sentences:
            sentence_terms = set(tokenize(sentence))

            overlap = len(query_terms.intersection(sentence_terms))

            if overlap:
                scored_sentences.append(
                    (overlap, sentence.strip())
                )

        if scored_sentences:
            scored_sentences.sort(
                key=lambda item: (-item[0], item[1])
            )

            selected.append(
                (
                    result.score,
                    result.chunk.document_id,
                    result.chunk.chunk_id,
                    scored_sentences[0][1]
                )
            )

    if not selected:
        return "Insufficient relevant evidence was retrieved to answer the query."

    selected.sort(key=lambda item: -item[0])

    answer_lines = []

    for score, document_id, chunk_id, sentence in selected:
        answer_lines.append(
            f"{sentence} [Source: {document_id}, chunk: {chunk_id}, "
            f"similarity: {score:.4f}]"
        )

    return "\n".join(answer_lines)


def build_knowledge_base(documents: List[Document]) -> VectorStore:

    if not documents:
        raise ValueError("At least one document is required.")

    if len(documents) > MAX_DOCUMENTS:
        raise ValueError("Too many documents.")

    seen_ids = set()
    store = VectorStore()

    for document in documents:
        document_id = validate_text(
            document.document_id,
            "Document ID"
        )

        if document_id in seen_ids:
            raise ValueError("Duplicate document ID.")

        seen_ids.add(document_id)

        content = validate_text(
            document.content,
            "Document content"
        )

        validated_document = Document(
            document_id=document_id,
            content=content
        )

        store.add(chunk_document(validated_document))

    return store


def main():

    parser = argparse.ArgumentParser(
        description="Standalone Retrieval-Augmented Generation system."
    )

    parser.add_argument(
        "--query",
        default="How does vector search retrieve relevant documents?",
        help="Question to answer."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K
    )

    args = parser.parse_args()

    documents = [
        Document(
            "DOC001",
            """
            Retrieval-Augmented Generation combines information retrieval
            with language generation. It retrieves relevant external
            information before generating a response. This approach
            improves factual grounding and reduces dependence on
            information stored in model parameters.
            """
        ),
        Document(
            "DOC002",
            """
            Embeddings represent text as numerical vectors. Semantic
            similarity can be estimated using cosine similarity.
            Vector databases store embeddings and support efficient
            nearest-neighbor retrieval.
            """
        ),
        Document(
            "DOC003",
            """
            Document chunking divides large documents into smaller
            overlapping sections. Chunk size and overlap influence
            retrieval quality. Smaller chunks improve precision while
            larger chunks preserve more context.
            """
        ),
        Document(
            "DOC004",
            """
            A RAG pipeline retrieves relevant chunks using an embedded
            query. The retrieved passages are supplied as context to
            a language model. The model generates an answer grounded
            in the retrieved information.
            """
        )
    ]

    try:
        store = build_knowledge_base(documents)

        results = store.search(
            args.query,
            args.top_k
        )

        print("\nRETRIEVED DOCUMENT CHUNKS")
        print("=" * 60)

        for result in results:
            print(
                f"\nDocument: {result.chunk.document_id}"
                f"\nChunk: {result.chunk.chunk_id}"
                f"\nSimilarity: {result.score:.4f}"
                f"\nText: {result.chunk.text}"
            )

        print("\nGENERATED ANSWER")
        print("=" * 60)

        print(generate_answer(args.query, results))

    except (ValueError, TypeError) as error:
        print(f"Input error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
