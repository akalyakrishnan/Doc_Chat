from utils.retriever import get_retriever

retriever = get_retriever()

docs = retriever.invoke(
    "How many permissions are allowed per month?"
)

for doc in docs:
    print(doc.page_content)
    print("-" * 50)