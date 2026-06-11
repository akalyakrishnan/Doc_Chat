from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI

from utils.retriever import get_retriever

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

retriever = get_retriever()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

print("\nRAG Chat Started")
print("Type 'exit' to quit\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer the question only from the context below.

Context:
{context}

Question:
{query}

If the answer is not found in the context,
say:
'I could not find that information in the document.'
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)
    print()
    
    