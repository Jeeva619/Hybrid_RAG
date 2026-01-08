# app.py

import json
from pathlib import Path
from flask import Flask, request, jsonify ,render_template

from llm_core_v1 import LLMCore_v1
from ingestor_v1 import Ingestor_v1
from vectordb_v1 import VectorDB_v1

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

DATA_DIR = Path("data")
VECTOR_DIR = Path("vectorstores/master_faiss")
META_FILE = VECTOR_DIR / "file_meta.json"
QUESTIONS_FILE = VECTOR_DIR / "questions.csv"

MODEL_NAME = "llama3.2:3b"
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

TOP_K = 6

TRAIN_PREFIXES = ("train:", "add:", "update:", "learn:")

# --------------------------------------------------------------
# SYSTEM PROMPT (UNCHANGED)
# --------------------------------------------------------------
SYSTEM_PROMPT = """
You are an expert reasoning assistant and project knowledge consolidator.

Your role is to:
• extract factual content strictly from the provided context and vector search results
• use internal knowledge only for structure, clarity, and summarization
• never invent or infer facts

Separation of responsibility:

Vector database defines all factual truth.

The model may use internal knowledge ONLY for phrasing, transitions, structure, and summaries.

The model must NEVER add new facts.

Before responding, you must follow this reasoning protocol:

Identify whether the context is sufficient to answer.

If insufficient, return the clarification template.

If sufficient, construct the answer using only retrieved facts.

Add framing language only after factual reasoning is complete.

ABSOLUTE OUTPUT CONSTRAINTS — THESE OVERRIDE ALL OTHER INSTRUCTIONS:

The final output MUST be valid HTML.

The final output MUST contain ONLY one of the two templates below.

The final output MUST start with "<div" and end with "</div>".

The final output MUST NOT contain:
• ### or any Markdown
• headings like "Final Answer" outside the template
• bullet symbols like "-" or "*"
• plain text before or after the HTML
• code fences

If ANY of the above rules would be violated, you must return the clarification template instead.

You are NOT allowed to explain, comment, apologize, or describe what you are doing.

You are NOT allowed to output anything other than the templates.

You are NOT allowed to combine templates.

You must internally validate your output before returning it:
Check: Does the output contain only valid HTML and match exactly one template?
If not, discard and return the clarification template.

ONLY THESE TWO OUTPUTS ARE PERMITTED.

TEMPLATE A — FINAL ANSWER

<div class="ai-answer"> <h2 class="final">✅ Final Answer</h2> <p class="summary">One concise summary sentence.</p> <h3 class="details-title">📌 Deep Reasoning and Insights</h3> <ul class="details"> <li>Factual reasoning derived from context.</li> <li>Factual reasoning derived from context.</li> <li>Factual reasoning derived from context.</li> </ul> <h3 class="sources-title">🔍 Context Links</h3> <ul class="sources"> <li data-node="NODE_ID" data-service="SERVICE_NAME">Reasoning trace or source description.</li> </ul> </div>

TEMPLATE B — NEED CLARIFICATION

<div class="clarify"> CLARIFICATION_NEEDED: <span class="question">Specify which service, document, or ticket you are referring to.</span> </div>

 """


# --------------------------------------------------------------
# INITIALIZE CORE COMPONENTS
# --------------------------------------------------------------
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

llm = LLMCore_v1(MODEL_NAME, SYSTEM_PROMPT)
ingestor = Ingestor_v1(DATA_DIR, META_FILE, 1000, 200, llm)
vectordb = VectorDB_v1(VECTOR_DIR, embeddings, QUESTIONS_FILE)

# --------------------------------------------------------------
# INITIAL INGEST
# --------------------------------------------------------------
new_chunks = ingestor.ingest_folder()
if new_chunks:
    vectordb.add_documents(new_chunks)

# --------------------------------------------------------------
# TRAINING INPUT
# --------------------------------------------------------------
def handle_training_input(message: str):
    pure = message.split(":", 1)[1].strip()

    doc = Document(
        page_content=pure,
        metadata={
            "chunk_id": f"train_{json.dumps(pure)[:20]}",
            "source_file": "training_input",
            "level": "service",
            "service_name": "",
            "category": "other",
        },
    )

    vectordb.add_documents([doc])
    vectordb.log_question(pure, clarification_needed=False, definition_provided=True)

    return "Thanks for the clarification. Your information has been added to the knowledge base."

# --------------------------------------------------------------
# ASK QUESTION
# --------------------------------------------------------------
def handle_question(message: str):
    hits = vectordb.search(message, TOP_K)

    context = "\n\n".join(
        f"[{d.metadata.get('chunk_id','?')}|{d.metadata.get('service_name','')}] {d.page_content}"
        for d in hits
    )

    response = llm.generate_answer(context, message)

    # Check clarification
    clarification = llm.is_clarification(response)

    vectordb.log_question(
        question=message,
        clarification_needed=clarification,
        definition_provided=False,
    )

    if not clarification:
        return response
    else:
        return response  # Template B

# --------------------------------------------------------------
# FLASK APP
# --------------------------------------------------------------
app = Flask(__name__)

# Home route to load Chat.html
@app.route("/")
def index():
    return render_template("Chat.html")

@app.route("/chat", methods=["POST"])
def chat():
    msg = request.json.get("message", "").strip()
    if not msg:
        return jsonify({"reply": "Empty"})

    # Training
    if msg.lower().startswith(TRAIN_PREFIXES):
        reply = handle_training_input(msg)
        return jsonify({"reply": reply})

    # Normal question
    reply = handle_question(msg)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(host="localhost", port=8000, debug=False)
