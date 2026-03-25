import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection
from langchain_openai import OpenAIEmbeddings
from langchain_milvus import Milvus
from langchain_openai import OpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain



def get_text_from_file(filename: str) -> str:
    with open("docs/example.txt", "r", encoding="utf-8") as f:
        document_text = f.read()
    return document_text

def get_vector_from_chunks(api_key: str, chunks: list[str]) -> list[list[float]]:
    embeddings_model = OpenAIEmbeddings(api_key=api_key)
    return [embeddings_model.embed_query(chunk) for chunk in chunks]

def create_collection(host: str, port: str, collection_name: str) -> Collection:
    connections.connect("default", host=host, port=port)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1536),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
    ]
    schema = CollectionSchema(fields=fields, description="Document chunks")
    return Collection(collection_name, schema)

def save_data_to_milvus(collection: Collection, vectors: list[list[float]], chunks: list[str]):
    collection.insert([vectors, chunks])
    collection.flush()

def create_retreiver(api_key: str, host: str, port: str, collection_name: str) -> VectorStoreRetriever:
    embeddings = OpenAIEmbeddings(api_key=api_key)

    vectorstore = Milvus(
        collection_name=collection_name,
        connection_args={"host": host, "port": port},
        embedding_function=embeddings,
        vector_field="embedding"

    )

    return vectorstore.as_retriever(search_kwargs={"k": 3})

if __name__ == '__main__':
    api_key = os.environ.get("OPENAI_API_KEY")
    milvus_host = os.environ.get("MILVUS_HOST")
    milvus_port = os.environ.get("MILVUS_PORT")
    collection_name = os.environ.get("COLLECTION_NAME")

    document_text = get_text_from_file("docs/example.txt")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_text(document_text)

    collection = create_collection(milvus_host, milvus_port, collection_name)
    vectors = get_vector_from_chunks(api_key, chunks)
    save_data_to_milvus(collection, vectors, chunks)

    retriever = create_retreiver(api_key, milvus_host, milvus_port, collection_name)

    llm = OpenAI(api_key=api_key, temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Ответь на вопрос, используя только контекст:\n{context}\n\nВопрос: {input}"
    )
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)


    query = "Что такое RAG?"
    result = rag_chain.invoke({"input": query})
    print(result["answer"])