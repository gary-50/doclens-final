from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from app.db.session import pooled_connect, row_to_dict, rows_to_dicts


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _placeholders(values: list[Any]) -> str:
    return ",".join("?" for _ in values)


class Repository:
    def __init__(self, connection: sqlite3.Connection | None = None):
        self.connection = connection or pooled_connect()
        self._external_connection = connection is not None

    def close(self) -> None:
        if self._external_connection:
            self.connection.close()
        else:
            self.connection.commit()

    # ===============================================
    # Project operations
    # ===============================================

    def create_project(
        self,
        *,
        project_id: str,
        name: str,
        description: str = "",
    ) -> dict[str, Any]:
        self.connection.execute(
            """
            INSERT INTO projects (id, name, description)
            VALUES (?, ?, ?)
            """,
            (project_id, name, description),
        )
        self.connection.commit()
        return self.get_project(project_id=project_id) or {}

    def list_projects(self) -> list[dict[str, Any]]:
        cursor = self.connection.execute(
            """
            SELECT * FROM projects
            ORDER BY created_at DESC
            """
        )
        return rows_to_dicts(cursor.fetchall())

    def get_project(self, *, project_id: str) -> dict[str, Any] | None:
        cursor = self.connection.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        )
        return row_to_dict(cursor.fetchone())

    def update_project(
        self,
        *,
        project_id: str,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any] | None:
        updates = []
        params = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if description is not None:
            updates.append("description = ?")
            params.append(description)

        if not updates:
            return self.get_project(project_id=project_id)

        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(project_id)

        self.connection.execute(
            f"UPDATE projects SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        self.connection.commit()
        return self.get_project(project_id=project_id)

    def delete_project(self, *, project_id: str) -> None:
        self.connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        self.connection.commit()

    # ===============================================
    # Document operations
    # ===============================================

    def create_document(
        self,
        *,
        document_id: str,
        project_id: str,
        doc_hash: str,
        filename: str,
        file_type: str,
        storage_path: Path,
    ) -> dict[str, Any]:
        self.connection.execute(
            """
            INSERT INTO documents
              (id, project_id, doc_hash, filename, file_type, storage_path, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'uploaded', CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
              project_id = excluded.project_id,
              doc_hash = excluded.doc_hash,
              filename = excluded.filename,
              file_type = excluded.file_type,
              storage_path = excluded.storage_path,
              status = CASE
                WHEN documents.status IN ('ready', 'processing') THEN documents.status
                ELSE 'uploaded'
              END,
              error_message = CASE
                WHEN documents.status = 'processing' THEN documents.error_message
                ELSE ''
              END,
              updated_at = CURRENT_TIMESTAMP
            """,
            (document_id, project_id, doc_hash, filename, file_type, str(storage_path)),
        )
        self.connection.commit()
        return self.get_document(document_id) or {}

    def list_documents(self, *, project_id: str | None = None) -> list[dict[str, Any]]:
        if project_id is None:
            rows = self.connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM documents WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return rows_to_dicts(rows)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        return row_to_dict(row)

    def delete_document(self, document_id: str) -> None:
        self.connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self.connection.commit()

    def update_document_status(
        self,
        document_id: str,
        status: str,
        *,
        page_count: int | None = None,
        error_message: str = "",
    ) -> None:
        updates = ["status = ?", "error_message = ?", "updated_at = CURRENT_TIMESTAMP"]
        params: list[Any] = [status, error_message]
        if page_count is not None:
            updates.insert(1, "page_count = ?")
            params.insert(1, page_count)
        params.append(document_id)
        self.connection.execute(
            f"UPDATE documents SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        self.connection.commit()

    def replace_pages(self, document_id: str, pages: list[dict[str, Any]]) -> None:
        self.connection.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
        self.connection.executemany(
            """
            INSERT INTO pages
              (id, document_id, page_no, image_path, width, height, raw_text, is_scanned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    page["id"],
                    document_id,
                    page["page_no"],
                    page["image_path"],
                    page["width"],
                    page["height"],
                    page.get("raw_text", ""),
                    1 if page.get("is_scanned") else 0,
                )
                for page in pages
            ],
        )
        self.connection.commit()

    def list_pages(self, document_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM pages WHERE document_id = ? ORDER BY page_no",
            (document_id,),
        ).fetchall()
        return rows_to_dicts(rows)

    def list_pages_for_documents(self, document_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not document_ids:
            return {}
        placeholders = _placeholders(document_ids)
        rows = self.connection.execute(
            f"""
            SELECT * FROM pages
            WHERE document_id IN ({placeholders})
            ORDER BY document_id, page_no
            """,
            document_ids,
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {document_id: [] for document_id in document_ids}
        for row in rows_to_dicts(rows):
            grouped.setdefault(str(row.get("document_id") or ""), []).append(row)
        return grouped

    def get_page(self, page_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM pages WHERE id = ?", (page_id,)).fetchone()
        return row_to_dict(row)

    def replace_evidence(self, document_id: str, evidence: list[dict[str, Any]]) -> None:
        self.connection.execute("DELETE FROM embeddings WHERE document_id = ?", (document_id,))
        self.connection.execute("DELETE FROM evidence WHERE document_id = ?", (document_id,))
        self.connection.executemany(
            """
            INSERT INTO evidence
              (id, document_id, page_id, page_no, type, title, content, bbox,
               source, model, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item["id"],
                    document_id,
                    item["page_id"],
                    item["page_no"],
                    item["type"],
                    item["title"],
                    item["content"],
                    json.dumps(item.get("bbox"), ensure_ascii=False)
                    if item.get("bbox") is not None
                    else "",
                    item.get("source", ""),
                    item.get("model", ""),
                    item.get("confidence"),
                    json.dumps(item.get("metadata") or {}, ensure_ascii=False),
                )
                for item in evidence
            ],
        )
        self.connection.commit()

    def list_evidence(
        self,
        document_id: str,
        *,
        page_no: int | None = None,
        mode: str = "multimodal",
    ) -> list[dict[str, Any]]:
        params: list[Any] = [document_id]
        where = "document_id = ?"
        if page_no is not None:
            where += " AND page_no = ?"
            params.append(page_no)
        if mode == "text":
            where += " AND type IN ('text', 'ocr_text')"
        elif mode == "summary":
            where += " AND type IN ('text', 'ocr_text', 'page_summary')"
        rows = self.connection.execute(
            f"SELECT * FROM evidence WHERE {where} ORDER BY page_no, id",
            params,
        ).fetchall()
        return [decode_evidence(row_to_dict(row) or {}) for row in rows]

    def list_evidence_for_documents(self, document_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not document_ids:
            return {}
        placeholders = _placeholders(document_ids)
        rows = self.connection.execute(
            f"""
            SELECT * FROM evidence
            WHERE document_id IN ({placeholders})
            ORDER BY document_id, page_no, id
            """,
            document_ids,
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {document_id: [] for document_id in document_ids}
        for row in rows:
            item = decode_evidence(row_to_dict(row) or {})
            grouped.setdefault(str(item.get("document_id") or ""), []).append(item)
        return grouped

    def evidence_stats(self, document_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT type, source, COUNT(*) AS count
            FROM evidence
            WHERE document_id = ?
            GROUP BY type, source
            ORDER BY type, source
            """,
            (document_id,),
        ).fetchall()
        return rows_to_dicts(rows)

    def get_evidence_by_ids(self, evidence_ids: list[str]) -> list[dict[str, Any]]:
        if not evidence_ids:
            return []
        placeholders = _placeholders(evidence_ids)
        rows = self.connection.execute(
            f"SELECT * FROM evidence WHERE id IN ({placeholders})",
            evidence_ids,
        ).fetchall()
        by_id = {row["id"]: decode_evidence(row_to_dict(row) or {}) for row in rows}
        return [by_id[item_id] for item_id in evidence_ids if item_id in by_id]

    def replace_embeddings(
        self,
        document_id: str,
        provider: str,
        model: str,
        embeddings: list[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            "DELETE FROM embeddings WHERE document_id = ? AND provider = ? AND model = ?",
            (document_id, provider, model),
        )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO embeddings
              (id, evidence_id, document_id, provider, model, vector, text_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item["id"],
                    item["evidence_id"],
                    document_id,
                    provider,
                    model,
                    json.dumps(item["vector"], ensure_ascii=False),
                    item["text_hash"],
                )
                for item in embeddings
            ],
        )
        self.connection.commit()

    def list_embeddings(
        self,
        document_id: str,
        provider: str,
        model: str,
        *,
        mode: str = "multimodal",
    ) -> list[dict[str, Any]]:
        type_filter = ""
        if mode == "text":
            type_filter = "AND ev.type IN ('text', 'ocr_text')"
        elif mode == "summary":
            type_filter = "AND ev.type IN ('text', 'ocr_text', 'page_summary')"
        rows = self.connection.execute(
            f"""
            SELECT em.*, ev.page_no, ev.type, ev.title, ev.content, ev.bbox, ev.source,
                   ev.model AS evidence_model, ev.metadata, ev.page_id
            FROM embeddings em
            JOIN evidence ev ON ev.id = em.evidence_id
            WHERE em.document_id = ? AND em.provider = ? AND em.model = ? {type_filter}
            ORDER BY ev.page_no, ev.id
            """,
            (document_id, provider, model),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = row_to_dict(row) or {}
            item["vector"] = json.loads(item["vector"])
            item["evidence"] = decode_evidence(
                {
                    "id": item["evidence_id"],
                    "document_id": document_id,
                    "page_id": item["page_id"],
                    "page_no": item["page_no"],
                    "type": item["type"],
                    "title": item["title"],
                    "content": item["content"],
                    "bbox": item["bbox"],
                    "source": item["source"],
                    "model": item["evidence_model"],
                    "metadata": item["metadata"],
                }
            )
            result.append(item)
        return result

    def embedding_stats(self, document_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT provider, model, COUNT(*) AS count
            FROM embeddings
            WHERE document_id = ?
            GROUP BY provider, model
            ORDER BY provider, model
            """,
            (document_id,),
        ).fetchall()
        return rows_to_dicts(rows)

    def embedding_stats_for_documents(self, document_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not document_ids:
            return {}
        placeholders = _placeholders(document_ids)
        rows = self.connection.execute(
            f"""
            SELECT document_id, provider, model, COUNT(*) AS count
            FROM embeddings
            WHERE document_id IN ({placeholders})
            GROUP BY document_id, provider, model
            ORDER BY document_id, provider, model
            """,
            document_ids,
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {document_id: [] for document_id in document_ids}
        for row in rows_to_dicts(rows):
            grouped.setdefault(str(row.get("document_id") or ""), []).append(row)
        return grouped

    def create_job(self, document_id: str, options: dict[str, Any]) -> dict[str, Any]:
        job_id = new_id("job")
        self.connection.execute(
            """
            INSERT INTO jobs (id, document_id, status, stage, message, percent, options)
            VALUES (?, ?, 'pending', 'pending', '等待后台任务启动', 0, ?)
            """,
            (job_id, document_id, json.dumps(options, ensure_ascii=False)),
        )
        self.connection.commit()
        return self.get_job(job_id) or {}

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        stage: str,
        message: str,
        percent: int,
        error_message: str = "",
    ) -> None:
        self.connection.execute(
            """
            UPDATE jobs
            SET status = ?, stage = ?, message = ?, percent = ?, error_message = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (status, stage, message, max(0, min(100, percent)), error_message, job_id),
        )
        self.connection.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return decode_job(row_to_dict(row)) if row else None

    def latest_job_for_document(self, document_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT * FROM jobs
            WHERE document_id = ?
            ORDER BY created_at DESC, updated_at DESC
            LIMIT 1
            """,
            (document_id,),
        ).fetchone()
        return decode_job(row_to_dict(row)) if row else None

    def job_stats(self, document_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM jobs
            WHERE document_id = ?
            GROUP BY status
            ORDER BY status
            """,
            (document_id,),
        ).fetchall()
        return rows_to_dicts(rows)

    def create_session(self, document_id: str, title: str = "") -> dict[str, Any]:
        session_id = new_id("qa")
        self.connection.execute(
            "INSERT INTO qa_sessions (id, document_id, title) VALUES (?, ?, ?)",
            (session_id, document_id, title),
        )
        self.connection.commit()
        row = self.connection.execute(
            "SELECT * FROM qa_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return row_to_dict(row) or {}

    def get_or_create_session(self, document_id: str, session_id: str | None) -> dict[str, Any]:
        if session_id:
            row = self.connection.execute(
                "SELECT * FROM qa_sessions WHERE id = ? AND document_id = ?",
                (session_id, document_id),
            ).fetchone()
            if row:
                return row_to_dict(row) or {}
        return self.create_session(document_id, "默认问答会话")

    def add_message(
        self,
        *,
        session_id: str,
        document_id: str,
        question: str,
        answer: str,
        evidence_ids: list[str],
        retrieval_mode: str,
        provider: str,
        model: str,
        latency_ms: int,
    ) -> dict[str, Any]:
        message_id = new_id("msg")
        self.connection.execute(
            """
            INSERT INTO qa_messages
              (id, session_id, document_id, question, answer, evidence_ids,
               retrieval_mode, provider, model, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                session_id,
                document_id,
                question,
                answer,
                json.dumps(evidence_ids, ensure_ascii=False),
                retrieval_mode,
                provider,
                model,
                latency_ms,
            ),
        )
        self.connection.commit()
        row = self.connection.execute(
            "SELECT * FROM qa_messages WHERE id = ?", (message_id,)
        ).fetchone()
        return decode_message(row_to_dict(row) or {})

    def list_messages(
        self,
        document_id: str,
        limit: int = 50,
        *,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        params: list[Any] = [document_id]
        where = "document_id = ?"
        if session_id:
            where += " AND session_id = ?"
            params.append(session_id)
        params.append(limit)
        rows = self.connection.execute(
            f"""
            SELECT * FROM qa_messages
            WHERE {where}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [decode_message(row_to_dict(row) or {}) for row in rows]

    def message_stats(self, document_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            """
            SELECT
              COUNT(*) AS message_count,
              COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
              COALESCE(MAX(latency_ms), 0) AS max_latency_ms
            FROM qa_messages
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()
        return row_to_dict(row) or {
            "message_count": 0,
            "avg_latency_ms": 0,
            "max_latency_ms": 0,
        }

    def message_stats_for_documents(self, document_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not document_ids:
            return {}
        placeholders = _placeholders(document_ids)
        rows = self.connection.execute(
            f"""
            SELECT
              document_id,
              COUNT(*) AS message_count,
              COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
              COALESCE(MAX(latency_ms), 0) AS max_latency_ms
            FROM qa_messages
            WHERE document_id IN ({placeholders})
            GROUP BY document_id
            """,
            document_ids,
        ).fetchall()
        default = {"message_count": 0, "avg_latency_ms": 0, "max_latency_ms": 0}
        grouped: dict[str, dict[str, Any]] = {document_id: dict(default) for document_id in document_ids}
        for row in rows_to_dicts(rows):
            grouped[str(row.get("document_id") or "")] = row
        return grouped

    # ===============================================
    # Project-level (cross-document) QA messages
    # ===============================================

    def create_project_session(
        self,
        *,
        project_id: str,
        title: str = "新对话",
        title_source: str = "auto",
    ) -> dict[str, Any]:
        session_id = new_id("pqa")
        self.connection.execute(
            """
            INSERT INTO project_qa_sessions (id, project_id, title, title_source)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, project_id, title or "新对话", title_source or "auto"),
        )
        self.connection.commit()
        return self.get_project_session(project_id=project_id, session_id=session_id) or {}

    def get_project_session(self, *, project_id: str, session_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM project_qa_sessions WHERE id = ? AND project_id = ?",
            (session_id, project_id),
        ).fetchone()
        return row_to_dict(row)

    def get_or_create_project_session(
        self,
        *,
        project_id: str,
        session_id: str | None,
    ) -> dict[str, Any]:
        if session_id:
            session = self.get_project_session(project_id=project_id, session_id=session_id)
            if session:
                return session
        return self.create_project_session(project_id=project_id)

    def list_project_sessions(self, project_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT
              s.*,
              COUNT(m.id) AS message_count,
              COALESCE(MAX(m.created_at), '') AS last_message_at
            FROM project_qa_sessions s
            LEFT JOIN project_qa_messages m ON m.session_id = s.id
            WHERE s.project_id = ?
            GROUP BY s.id
            ORDER BY
              CASE WHEN last_message_at = '' THEN s.updated_at ELSE last_message_at END DESC,
              s.created_at DESC
            """,
            (project_id,),
        ).fetchall()
        return rows_to_dicts(rows)

    def update_project_session(
        self,
        *,
        project_id: str,
        session_id: str,
        title: str | None = None,
        title_source: str | None = None,
    ) -> dict[str, Any] | None:
        updates: list[str] = []
        params: list[Any] = []
        if title is not None:
            updates.append("title = ?")
            params.append(title.strip() or "新对话")
        if title_source is not None:
            updates.append("title_source = ?")
            params.append(title_source)
        if not updates:
            return self.get_project_session(project_id=project_id, session_id=session_id)
        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.extend([session_id, project_id])
        self.connection.execute(
            f"UPDATE project_qa_sessions SET {', '.join(updates)} WHERE id = ? AND project_id = ?",
            params,
        )
        self.connection.commit()
        return self.get_project_session(project_id=project_id, session_id=session_id)

    def delete_project_session(self, *, project_id: str, session_id: str) -> bool:
        session = self.get_project_session(project_id=project_id, session_id=session_id)
        if not session:
            return False
        self.connection.execute(
            "DELETE FROM project_qa_messages WHERE project_id = ? AND session_id = ?",
            (project_id, session_id),
        )
        self.connection.execute(
            "DELETE FROM project_qa_sessions WHERE id = ? AND project_id = ?",
            (session_id, project_id),
        )
        self.connection.commit()
        return True

    def add_project_message(
        self,
        *,
        session_id: str | None,
        project_id: str,
        question: str,
        answer: str,
        evidence_ids: list[str],
        document_ids: list[str],
        retrieval_mode: str,
        provider: str,
        model: str,
        latency_ms: int,
    ) -> dict[str, Any]:
        message_id = new_id("pmsg")
        self.connection.execute(
            """
            INSERT INTO project_qa_messages
              (id, session_id, project_id, question, answer, evidence_ids, document_ids,
               retrieval_mode, provider, model, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                session_id,
                project_id,
                question,
                answer,
                json.dumps(evidence_ids, ensure_ascii=False),
                json.dumps(document_ids, ensure_ascii=False),
                retrieval_mode,
                provider,
                model,
                latency_ms,
            ),
        )
        if session_id:
            self.connection.execute(
                "UPDATE project_qa_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,),
            )
        self.connection.commit()
        row = self.connection.execute(
            "SELECT * FROM project_qa_messages WHERE id = ?", (message_id,)
        ).fetchone()
        return decode_project_message(row_to_dict(row) or {})

    def list_project_messages(
        self,
        project_id: str,
        limit: int = 50,
        *,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        params: list[Any] = [project_id]
        where = "project_id = ?"
        if session_id:
            where += " AND session_id = ?"
            params.append(session_id)
        params.append(limit)
        rows = self.connection.execute(
            f"""
            SELECT * FROM project_qa_messages
            WHERE {where}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [decode_project_message(row_to_dict(row) or {}) for row in rows]


def decode_evidence(item: dict[str, Any]) -> dict[str, Any]:
    raw_bbox = item.get("bbox") or ""
    if isinstance(raw_bbox, str) and raw_bbox:
        try:
            item["bbox"] = json.loads(raw_bbox)
        except json.JSONDecodeError:
            item["bbox"] = None
    elif raw_bbox == "":
        item["bbox"] = None
    raw_metadata = item.get("metadata") or "{}"
    if isinstance(raw_metadata, str):
        try:
            item["metadata"] = json.loads(raw_metadata)
        except json.JSONDecodeError:
            item["metadata"] = {}
    return item


def decode_job(item: dict[str, Any] | None) -> dict[str, Any] | None:
    if item is None:
        return None
    raw_options = item.get("options") or "{}"
    if isinstance(raw_options, str):
        try:
            item["options"] = json.loads(raw_options)
        except json.JSONDecodeError:
            item["options"] = {}
    return item


def decode_message(item: dict[str, Any]) -> dict[str, Any]:
    raw_ids = item.get("evidence_ids") or "[]"
    if isinstance(raw_ids, str):
        try:
            item["evidence_ids"] = json.loads(raw_ids)
        except json.JSONDecodeError:
            item["evidence_ids"] = []
    return item


def decode_project_message(item: dict[str, Any]) -> dict[str, Any]:
    item = decode_message(item)
    raw_doc_ids = item.get("document_ids") or "[]"
    if isinstance(raw_doc_ids, str):
        try:
            item["document_ids"] = json.loads(raw_doc_ids)
        except json.JSONDecodeError:
            item["document_ids"] = []
    return item
