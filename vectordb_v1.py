# vectordb_v1.py

import csv
from pathlib import Path
from datetime import datetime
from langchain_community.vectorstores import FAISS


class VectorDB_v1:
    def __init__(self, vector_dir: Path, embeddings, questions_file: Path):
        self.vector_dir = vector_dir
        self.embeddings = embeddings
        self.questions_file = questions_file

        self.vector_dir.mkdir(parents=True, exist_ok=True)

        index_file = self.vector_dir / "index.faiss"
        if index_file.exists():
            self.db = FAISS.load_local(
                str(self.vector_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            self.db = None

        if not self.questions_file.exists():
            with open(self.questions_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "question", "clarification_needed", "definition_provided"])

    # --------------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------------
    def save(self):
        self.db.save_local(str(self.vector_dir))

    # --------------------------------------------------------
    # ADD DOCUMENTS
    # --------------------------------------------------------
    def add_documents(self, docs):
        if self.db is None:
            self.db = FAISS.from_documents(docs, self.embeddings)
        else:
            self.db.add_documents(docs)
        self.save()

    # --------------------------------------------------------
    # SEARCH
    # --------------------------------------------------------
    def search(self, text, k=6):
        if not self.db:
            return []
        return self.db.similarity_search(text, k=k)

    # --------------------------------------------------------
    # LOG QUESTIONS
    # --------------------------------------------------------
    def log_question(self, question, clarification_needed, definition_provided):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.questions_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                question,
                "YES" if clarification_needed else "NO",
                "YES" if definition_provided else "NO",
            ])
