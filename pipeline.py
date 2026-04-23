"""
Multi-Agent Pipeline — Standalone Script
Shows the full Research → Writer → Critic flow
Used during development in Google Colab
"""

# STEP 1 — Install dependencies
# !pip install -q transformers langchain langchain-community
#              langchain-text-splitters faiss-cpu sentence-transformers pypdf

# STEP 2 — Load PDF and build FAISS vectorstore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load your PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()
print("Pages loaded:", len(documents))

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print("Total chunks:", len(chunks))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.from_documents(chunks, embeddings)
print("FAISS vectorstore created!")

# STEP 3 — Research Agent
def research_agent(question: str) -> str:
    docs = vectorstore.similarity_search(question, k=3)
    results = []
    for i, doc in enumerate(docs):
        results.append(f"Result {i+1}:\n{doc.page_content}")
    return "\n\n".join(results)

# STEP 4 — Writer Agent
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

writer_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200,
    device=-1
)
writer_llm = HuggingFacePipeline(pipeline=writer_pipeline)

writer_prompt = ChatPromptTemplate.from_template("""
You are a Writer Agent.
Convert ALL the research notes into a clear, structured explanation.
Do NOT add new information.

Research Notes:
{research}

Final Answer:
""")

writer_chain = writer_prompt | writer_llm | StrOutputParser()

def writer_agent(question: str) -> str:
    research = research_agent(question)
    research = "All points must be explained:\n• " + research
    output = writer_chain.invoke({"research": research})
    if "Final Answer:" in output:
        output = output.split("Final Answer:")[-1].strip()
    return output

# STEP 5 — Critic Agent
critic_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    max_new_tokens=80,
    device=-1
)
critic_llm = HuggingFacePipeline(pipeline=critic_pipeline)

critic_prompt = ChatPromptTemplate.from_template("""
You are a Critic Agent.

FORMAT ONLY:
Status: ACCEPT or REVISE
Feedback: <one sentence>

Research Notes:
{research}

Final Answer:
{answer}
""")

critic_chain = critic_prompt | critic_llm | StrOutputParser()

def critic_agent(question: str) -> dict:
    research = research_agent(question)
    answer = writer_agent(question)
    critique = critic_chain.invoke({
        "research": research,
        "answer": answer
    })
    if "Status:" in critique:
        critique = "Status: " + critique.split("Status:")[-1].strip()
    return {"final_answer": answer, "critic_feedback": critique}

# STEP 6 — Test the full pipeline
question = "What is the main topic of this document?"
result = critic_agent(question)

print("=== FINAL ANSWER ===")
print(result["final_answer"])
print("\n=== CRITIC FEEDBACK ===")
print(result["critic_feedback"])
