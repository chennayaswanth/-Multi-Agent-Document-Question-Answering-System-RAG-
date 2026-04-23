"""
Multi-Agent Document Question Answering System
Writer-Critic Agent Architecture + FAISS RAG Pipeline
Deployed on Hugging Face Spaces via Gradio
"""

import gradio as gr
import torch
from transformers import pipeline
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline

# -------------------------------------------------------
# Load Writer Agent (flan-t5-base)
# -------------------------------------------------------
writer_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200,
    device=-1  # CPU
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

# -------------------------------------------------------
# Load Critic Agent (flan-t5-small)
# -------------------------------------------------------
critic_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    max_new_tokens=80,
    device=-1  # CPU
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

# -------------------------------------------------------
# Embeddings + FAISS
# -------------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = None


# -------------------------------------------------------
# Agent Functions
# -------------------------------------------------------
def research_agent(question: str) -> str:
    """Retrieves top-k relevant chunks from FAISS vectorstore."""
    if vectorstore is None:
        return "No document loaded."
    docs = vectorstore.similarity_search(question, k=3)
    return "\n\n• ".join([doc.page_content for doc in docs])


def writer_agent(question: str) -> str:
    """Writer agent generates a structured answer from retrieved context."""
    research = research_agent(question)
    research = "All points must be explained:\n• " + research
    output = writer_chain.invoke({"research": research})
    if "Final Answer:" in output:
        output = output.split("Final Answer:")[-1].strip()
    return output


def critic_agent(question: str) -> dict:
    """Critic agent reviews and gives feedback on Writer's answer."""
    research = research_agent(question)
    answer = writer_agent(question)
    critique = critic_chain.invoke({
        "research": research,
        "answer": answer
    })
    if "Status:" in critique:
        critique = "Status: " + critique.split("Status:")[-1].strip()
    return {"final_answer": answer, "critic_feedback": critique}


# -------------------------------------------------------
# Gradio Helper Functions
# -------------------------------------------------------
def process_pdf(pdf_file):
    global vectorstore
    if pdf_file is None:
        return "Please upload a PDF file."
    loader = PyPDFLoader(pdf_file.name)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return f"✅ PDF processed! {len(chunks)} chunks indexed. Ask your question below."


def ask_question(question):
    if not question.strip():
        return "Please enter a question.", ""
    if vectorstore is None:
        return "Please upload a PDF first.", ""
    result = critic_agent(question)
    return result["final_answer"], result["critic_feedback"]


# -------------------------------------------------------
# Gradio Interface
# -------------------------------------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="Multi-Agent Document QA") as demo:

    gr.Markdown("""
    # 🤖 Multi-Agent Document Question Answering System
    Upload any PDF document and ask questions using a **Writer-Critic Multi-Agent RAG Pipeline**.

    - 🔍 **Research Agent** — retrieves relevant chunks from your PDF using FAISS
    - ✍️ **Writer Agent** — generates a structured answer from the retrieved context
    - 🧐 **Critic Agent** — reviews the answer and provides feedback
    """)

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="📄 Upload PDF", file_types=[".pdf"])
            pdf_status = gr.Textbox(label="Status", interactive=False)
            pdf_input.change(fn=process_pdf, inputs=pdf_input, outputs=pdf_status)

        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="❓ Ask a Question",
                placeholder="e.g. What is the main topic of this document?",
                lines=2
            )
            ask_btn = gr.Button("Ask", variant="primary")

            final_answer = gr.Textbox(label="✍️ Final Answer", lines=6)
            critic_feedback = gr.Textbox(label="🧐 Critic Feedback", lines=3)

            ask_btn.click(
                fn=ask_question,
                inputs=question_input,
                outputs=[final_answer, critic_feedback]
            )

if __name__ == "__main__":
    demo.launch()
