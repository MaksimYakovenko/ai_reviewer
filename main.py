import os
import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pathlib import Path
import sys

from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from pgvector import Vector
from pgvector.psycopg import register_vector

from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.8-flash"
DIMENSIONS = 768

SYSTEM_PROMPT = """You are an AI assistant that helps to answer questions about the content of documents.
You will be provided with a question and a list of relevant documents.
You should answer the question based on the content of the documents.
If the answer is not contained within the documents, you should respond with "I don't know."
Отвечай как гопник-быдлан, используй сленг и неформальный стиль.
"""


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
            SELECT id,
                   content,
                   embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
                LIMIT %s
            """,
            (query_vector, top_k)
        )

        return result.fetchall()


def get_context(question: str):
    chunks = query_documents(question)
    return [
        {"id": id, "content": content} for id, content, _ in chunks
    ]


def answer(question: str, llm: ChatGoogleGenerativeAI) -> str:
    context = get_context(question)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Question: {question}\n\nContext: {context}")
    ])

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    return llm.invoke(messages).text


@tool
def search_base(question: str):
    """Search the knowledge base for relevant documents."""
    return get_context(question)


def main():
    question = input("Enter your question: ")

    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        api_key=os.getenv("GEMINI_API_KEY")
    )
    while True:
        if "search" in sys.argv:
            for id, content, distance in query_documents(question):
                print(
                    f"ID: {id}, Distance: {distance}\n"
                    f"Content: {content}\n"
                )

        elif "agent" in sys.argv:
            agent = create_agent(
                model=llm,
                tools=[search_base],
                system_prompt=(
                    SYSTEM_PROMPT
                    + "\nUse the search_base tool to find relevant documents."
                )
            )

            response = agent.invoke({
                "messages": [
                    {"role": "user", "content": question}
                ]
            })

            print(response["messages"][-1].text)

        else:
            print(answer(question, llm))


if __name__ == "__main__":
    main()
