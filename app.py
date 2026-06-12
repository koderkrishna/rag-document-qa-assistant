from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# Read document
with open("data/company_policy.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print("Chunks Created:")
for chunk in chunks:
    print(chunk)

# Create embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create ChromaDB collection
client = chromadb.Client()

collection = client.create_collection(
    name="company_docs"
)

# Store chunks in vector database
for i, chunk in enumerate(chunks):

    embedding = model.encode(chunk).tolist()

    collection.add(
        ids=[str(i)],
        embeddings=[embedding],
        documents=[chunk]
    )

# Ask question
question = "How many annual leaves are allowed?"

query_embedding = model.encode(question).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\nQuestion:")
print(question)

print("\nRetrieved Context:")

for doc in results["documents"][0]:
    print(doc)