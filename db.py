import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "gateway_logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
     CREATE TABLE IF NOT EXISTS request_logs(
     request_id TEXT PRIMARY KEY,
     timestamp TEXT NOT NULL,
     model TEXT,
     status TEXT NOT NULL,
     latency_ms REAL,
     input_tokens INTEGER,
     output_tokens INTEGER,
     stop_reason TEXT,
     prompt TEXT,
     response_text TEXT,
     error TEXT,
     served_by TEXT,
     quality_flag TEXT
     )
    """)
    conn.commit()
    conn.close()

def log_request(entry:dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
    INSERT INTO request_logs
    ( request_id, timestamp, model, status, latency_ms, input_tokens, output_tokens,stop_reason, prompt, response_text, error, served_by,quality_flag)
    VALUES(:request_id, :timestamp, :model, :status,:latency_ms,:input_tokens,:output_tokens,:stop_reason,:prompt,:response_text,:error, :served_by, :quality_flag)
    
    """,entry)
    conn.commit()
    conn.close()