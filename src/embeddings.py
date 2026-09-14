from langchain_huggingface import HuggingFaceEmbeddings


def create_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


if __name__ == "__main__":
    embeddings = create_embedding_model()

    text = "What is inheritance in Java?"

    vector = embeddings.embed_query(text)

    print("Embedding created successfully!")
    print("Vector size:", len(vector))
    print("First 10 values:", vector[:10])
    