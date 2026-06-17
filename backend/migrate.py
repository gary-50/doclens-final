"""
Migration script to add projects feature.

This script:
1. Adds projects table
2. Adds project_id column to documents table
3. Creates a default project
4. Migrates existing documents to the default project
"""

import sqlite3
from pathlib import Path

# Path to the database
DB_PATH = Path(__file__).parent.parent / "storage" / "doclens.sqlite3"


def migrate():
    if not DB_PATH.exists():
        print(f"Database not found at {DB_PATH}")
        print("No migration needed - run the application to create a fresh database with the new schema.")
        return

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    try:
        # Check if projects table already exists
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='projects'"
        )
        if cursor.fetchone():
            print("[OK] Projects table already exists")
        else:
            print("Creating projects table...")
            cursor.execute(
                """
                CREATE TABLE projects (
                  id TEXT PRIMARY KEY,
                  name TEXT NOT NULL,
                  description TEXT NOT NULL DEFAULT '',
                  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            print("[OK] Projects table created")

        # Check if documents table has project_id column
        cursor.execute("PRAGMA table_info(documents)")
        columns = [row[1] for row in cursor.fetchall()]

        if "project_id" in columns:
            print("[OK] Documents table already has project_id column")
        else:
            print("Adding project_id column to documents table...")

            # Create a backup table with the new schema
            cursor.execute(
                """
                CREATE TABLE documents_new (
                  id TEXT PRIMARY KEY,
                  project_id TEXT NOT NULL DEFAULT 'default',
                  doc_hash TEXT NOT NULL,
                  filename TEXT NOT NULL,
                  file_type TEXT NOT NULL,
                  storage_path TEXT NOT NULL,
                  page_count INTEGER NOT NULL DEFAULT 0,
                  status TEXT NOT NULL DEFAULT 'uploaded',
                  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                  error_message TEXT NOT NULL DEFAULT '',
                  FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
                )
                """
            )

            # Copy data from old table to new table
            cursor.execute(
                """
                INSERT INTO documents_new
                  (id, project_id, doc_hash, filename, file_type, storage_path,
                   page_count, status, created_at, updated_at, error_message)
                SELECT
                  id, 'default', doc_hash, filename, file_type, storage_path,
                  page_count, status, created_at, updated_at, error_message
                FROM documents
                """
            )

            # Drop old table and rename new table
            cursor.execute("DROP TABLE documents")
            cursor.execute("ALTER TABLE documents_new RENAME TO documents")

            # Recreate index
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_id)"
            )

            print("[OK] Documents table updated with project_id column")

        # Create default project if it doesn't exist
        cursor.execute("SELECT * FROM projects WHERE id = 'default'")
        if cursor.fetchone():
            print("[OK] Default project already exists")
        else:
            print("Creating default project...")
            cursor.execute(
                """
                INSERT INTO projects (id, name, description)
                VALUES ('default', '默认项目', '系统默认项目，包含所有未分类的文档')
                """
            )
            print("[OK] Default project created")

        # Count documents in default project
        cursor.execute(
            "SELECT COUNT(*) FROM documents WHERE project_id = 'default'"
        )
        count = cursor.fetchone()[0]
        print(f"[OK] {count} documents in default project")

        conn.commit()
        print("\n[SUCCESS] Migration completed successfully!")

    except Exception as e:
        conn.rollback()
        print(f"\n[ERROR] Migration failed: {e}")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    migrate()
