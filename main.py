import os
import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pathlib import Path

from pgvector import Vector
from pgvector.psycopg import register_vector

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


class EmbeddingTaskType(str):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.getenv("GEMINI_API_KEY")) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                output_dimensionality=DIMENSIONS,
                task_type=task_type
            )
        )
    return [embedding.values for embedding in response.embeddings]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*.md")
    path_texts = [path.read_text(encoding="utf-8") for path in paths]

    with (psycopg.connect(DATABASE_URL) as conn):
        conn.execute("""
                     CREATE
                     EXTENSION IF NOT EXISTS vector
            WITH SCHEMA public
                     """)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks
             (
                id SERIAL PRIMARY KEY,
                content TEXT,
                embedding VECTOR({DIMENSIONS})
            )
        """)

        register_vector(conn)
        vectors = embed(path_texts, EmbeddingTaskType.RETRIEVAL_DOCUMENT)
        for text, vector in zip(path_texts, vectors):
            conn.execute(
                """INSERT INTO chunks (content, embedding)
                   VALUES (%s, %s)""",
                (text, Vector(vector))
            )


def query_documents(
    query: str,
    top_k: int = 5
) -> list[tuple[int, str, float]]:

    query_vector = Vector(
        embed([query], EmbeddingTaskType.RETRIEVAL_QUERY)[0]
    )

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        result = conn.execute(
            """
            SELECT
                id,
                content,
                embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (query_vector, top_k)
        )

        return result.fetchall()


def main():
    question = input("Enter your question: ")

    for id, content, distance, in query_documents(question):
        print(f"ID: {id}, Distance: {distance}\nContent: {content}\n")


if __name__ == "__main__":
    main()
