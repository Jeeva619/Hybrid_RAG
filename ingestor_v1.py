# ingestor_v1.py

import json
from pathlib import Path
import openpyxl
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

try:
    import docx
except ImportError:
    docx = None


class Ingestor_v1:
    def __init__(self, data_dir: Path, meta_path: Path, chunk_size=1000, overlap=200, llm=None):
        self.data_dir = data_dir
        self.meta_path = meta_path
        self.chunk_size = chunk_size
        self.chunk_overlap = overlap
        self.llm = llm

        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD META
    # --------------------------------------------------------
    def load_meta(self) -> dict:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {}

    def save_meta(self, meta: dict):
        self.meta_path.write_text(json.dumps(meta, indent=2))

    def is_file_processed(self, fp: Path, meta: dict) -> bool:
        return meta.get(fp.name) == str(fp.stat().st_mtime)

    # --------------------------------------------------------
    # FILE LOADING
    # --------------------------------------------------------
    def load_file(self, fp: Path):
        ext = fp.suffix.lower()
        if ext == ".pdf":
            return PyPDFLoader(str(fp)).load()
        elif ext in (".docx", ".doc"):
            if not docx:
                raise RuntimeError("python-docx is not installed")
            d = docx.Document(str(fp))
            text = "\n".join(p.text for p in d.paragraphs)
            return [Document(page_content=text, metadata={"source": fp.name})]
        else:
            text = fp.read_text(encoding="utf-8", errors="ignore")
            return [Document(page_content=text, metadata={"source": fp.name})]
    def load_irregular_excel(fp: Path):
        wb = openpyxl.load_workbook(str(fp), data_only=True)
        ws = wb.active
        
        docs = []
        
        current_case_id = None
        current_service = None

        for row in ws.iter_rows(values_only=True):
            clean = [str(c).strip() if c else "" for c in row]

            # skip empty row
            if all(c == "" for c in clean):
                continue

            # detect Case ID (OTCI, ticket, BUG, etc.)
            if clean[0].lower().startswith(("otci", "tc", "ticket", "bug")):
                current_case_id = clean[0]

            # detect service (2nd column)
            if len(clean) > 1 and clean[1] not in ("", "Services"):
                current_service = clean[1]

            # detect a test case row via column C (description)
            if len(clean) > 2 and clean[2] not in ("", "Test cases"):
                test_case = clean[2]
                expected = clean[3] if len(clean) > 3 else ""
                pass_fail = clean[4] if len(clean) > 4 else ""
                notes = clean[5] if len(clean) > 5 else ""

                # create page_content for embeddings
                page_text = (
                    f"Case ID: {current_case_id or ''}\n"
                    f"Service: {current_service or ''}\n"
                    f"Test Case: {test_case}\n"
                    f"Expected Result: {expected}\n"
                    f"Status: {pass_fail}\n"
                    f"Notes: {notes}"
                )

                docs.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source": fp.name,
                            "case_id": current_case_id or "",
                            "service": current_service or "",
                            "type": "qa_test_case"
                        }
                    )
                )

        return docs
    # --------------------------------------------------------
    # CHUNKING
    # --------------------------------------------------------
    def chunk_docs(self, docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
        )
        chunks = splitter.split_documents(docs)
        for i, c in enumerate(chunks):
            c.metadata["chunk_id"] = f"{Path(c.metadata.get('source','unknown')).stem}_chunk_{i+1}"
        return chunks

    # --------------------------------------------------------
    # CLASSIFY CHUNKS
    # --------------------------------------------------------
    def classify_chunks(self, chunks):
        for c in chunks:
            cls = self.llm.classify_chunk(c.page_content)
            c.metadata.update(cls)
            c.metadata["source_file"] = c.metadata.get("source", "unknown")

    # --------------------------------------------------------
    # INGEST FOLDER
    # --------------------------------------------------------
    def ingest_folder(self):
        meta = self.load_meta()
        new_chunks = []

        for fp in sorted(self.data_dir.glob("*")):
            if not fp.is_file():
                continue

            if self.is_file_processed(fp, meta):
                continue

            docs = self.load_file(fp)
            chunks = self.chunk_docs(docs)
            self.classify_chunks(chunks)

            new_chunks.extend(chunks)
            meta[fp.name] = str(fp.stat().st_mtime)

        self.save_meta(meta)
        return new_chunks
