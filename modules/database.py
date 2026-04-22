import sqlite3
import json
import logging
import zlib
import bcrypt
from datetime import datetime
from typing import Optional, List, Dict
from config import DB_PATH

logger = logging.getLogger(__name__)

def init_db():
    """Module-level init function expected by the new PaperMind router."""
    db = DatabaseManager(DB_PATH)
    return db

class DatabaseManager:
    """
    Manages SQLite persistence for Users, Papers, Summaries, and Analytics.
    """
    
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_tables()

    def _init_tables(self):
        """Initialize all PaperMind tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # 1. Users Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)
            
            # 2. Papers Table (Metadata)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                authors TEXT,
                domain TEXT,
                source TEXT,
                url TEXT,
                filename TEXT,
                abstract TEXT,
                keywords TEXT,
                word_count INTEGER,
                page_count INTEGER,
                starred INTEGER DEFAULT 0,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """)
            
            # 3. Paper Data Tables (JSON Blobs)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS paper_details (
                paper_id INTEGER PRIMARY KEY,
                summaries_json BLOB,
                insights_json BLOB,
                analytics_json BLOB,
                nlp_json BLOB,
                FOREIGN KEY (paper_id) REFERENCES papers (id) ON DELETE CASCADE
            )
            """)
            conn.commit()

    # ── User Auth ─────────────────────────────────────────────────────────────

    def register_user(self, username: str, full_name: str, password: str) -> bool:
        try:
            salt = bcrypt.gensalt()
            password_hash = bcrypt.hashpw(password.encode('utf-8'), salt)
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO users (username, full_name, password_hash) VALUES (?, ?, ?)",
                             (username, full_name, password_hash))
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
        except Exception as e:
            logger.error(f"Reg err: {e}")
            return False

    def authenticate_user(self, username: str, password: str) -> Dict:
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, username, full_name, password_hash FROM users WHERE username = ?", (username,))
                row = cursor.fetchone()
                if not row: return {"status": "user_not_found"}
                
                user_id, uname, fname, stored_hash = row
                if bcrypt.checkpw(password.encode('utf-8'), stored_hash):
                    return {"status": "success", "user": {"id": user_id, "username": uname, "full_name": fname}}
                return {"status": "invalid_password"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Paper Storage ─────────────────────────────────────────────────────────

    def save_paper(self, user_id: int, data: Dict) -> int:
        """Saves paper metadata and returns the new ID."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                INSERT INTO papers (user_id, title, authors, domain, source, url, filename, abstract, keywords, word_count, page_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    user_id,
                    data.get("title", "Untitled"),
                    ", ".join(data.get("authors", [])),
                    data.get("domain", "General"),
                    data.get("source", "upload"),
                    data.get("url", ""),
                    data.get("filename", ""),
                    data.get("abstract", ""),
                    json.dumps(data.get("keywords", [])),
                    data.get("word_count", 0),
                    data.get("page_count", 0)
                ))
                paper_id = cursor.lastrowid
                
                # Init the details slot
                cursor.execute("INSERT INTO paper_details (paper_id) VALUES (?)", (paper_id,))
                conn.commit()
                return paper_id
        except Exception as e:
            logger.error(f"Save paper failed: {e}")
            return -1

    def update_paper_details(self, paper_id: int, col_name: str, data: Dict):
        """Update a specific JSON blob in paper_details (summaries, insights, etc)."""
        try:
            blob = zlib.compress(json.dumps(data).encode('utf-8'))
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(f"UPDATE paper_details SET {col_name} = ? WHERE paper_id = ?", (blob, paper_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Update detail fail: {e}")

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def get_user_papers(self, user_id: int, search: str = "", limit: int = 20) -> List[Dict]:
        try:
            query = "SELECT * FROM papers WHERE user_id = ?"
            params = [user_id]
            if search:
                query += " AND (title LIKE ? OR domain LIKE ? OR keywords LIKE ?)"
                params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])
            query += " ORDER BY processed_at DESC LIMIT ?"
            params.append(limit)
            
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(query, params)
                return [dict(r) for r in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Fetch history fail: {e}")
            return []

    def get_full_analysis(self, paper_id: int, user_id: int) -> Optional[Dict]:
        """Reconstruct full analysis dict from DB."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                # Get meta
                cursor.execute("SELECT * FROM papers WHERE id = ? AND user_id = ?", (paper_id, user_id))
                p_row = cursor.fetchone()
                if not p_row: return None
                
                # Get details
                cursor.execute("SELECT * FROM paper_details WHERE paper_id = ?", (paper_id,))
                d_row = cursor.fetchone()
                
                analysis = dict(p_row)
                analysis["keywords"] = json.loads(analysis["keywords"])
                
                if d_row:
                    for key in ["summaries_json", "insights_json", "analytics_json", "nlp_json"]:
                        if d_row[key]:
                            field = key.replace("_json", "")
                            analysis[field] = json.loads(zlib.decompress(d_row[key]).decode('utf-8'))
                
                return analysis
        except Exception as e:
            logger.error(f"Load full fail: {e}")
            return None

    def toggle_star(self, paper_id: int, user_id: int):
        with sqlite3.connect(self.db_path) as conn:
            # Use COALESCE to ensure we don't hit NULL - 1 issues
            conn.execute("UPDATE papers SET starred = 1 - COALESCE(starred, 0) WHERE id = ? AND user_id = ?", (paper_id, user_id))
            conn.commit()

    def delete_paper(self, paper_id: int, user_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM papers WHERE id = ? AND user_id = ?", (paper_id, user_id))
            conn.commit()
