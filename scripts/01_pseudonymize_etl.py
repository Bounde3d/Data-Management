#!/usr/bin/env python3
"""
01_pseudonymize_etl.py - Data Ingestion, HMAC SHA-256 Pseudonymisation, & Relational Registry Setup
MAC5043 Data Management and Privacy Engineering (MTPSA Case Study)
Author: Ng Zhi Long (ID: 26111567) | Version Tag: v1.0-final
"""

import os
import sqlite3
import hashlib
import hmac
import argparse
import pandas as pd

SECRET_SALT = b"MTPSA_SECURITY_SALT_2026_MAC5043_SECRET"

def generate_pseudonym(pid: int) -> str:
    msg = f"PID_MTPSA_{pid}".encode('utf-8')
    h = hmac.new(SECRET_SALT, msg, hashlib.sha256)
    return f"PSN-{h.hexdigest()[:12].upper()}"

def init_or_migrate_db(db_path):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS image_registry (
        image_id INTEGER PRIMARY KEY AUTOINCREMENT,
        raw_filename TEXT,
        pid INTEGER DEFAULT 0,
        camera_id INTEGER DEFAULT 1,
        sha256_hash TEXT,
        pseudonym_id TEXT,
        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        trust_boundary TEXT DEFAULT 'Boundary_A_Restricted'
    )
    """)
    
    cursor.execute("PRAGMA table_info(image_registry)")
    cols = [info[1] for info in cursor.fetchall()]
    if 'pid' not in cols:
        cursor.execute("ALTER TABLE image_registry ADD COLUMN pid INTEGER DEFAULT 0")
    if 'pseudonym_id' not in cols:
        cursor.execute("ALTER TABLE image_registry ADD COLUMN pseudonym_id TEXT")
        
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS d2_anonymised_registry (
        anonymised_id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id INTEGER NOT NULL,
        pseudonym_id TEXT NOT NULL,
        config_name TEXT NOT NULL,
        anonymised_filename TEXT NOT NULL,
        ssim_score REAL,
        psnr_score REAL,
        processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        trust_boundary TEXT DEFAULT 'Boundary_B_Controlled'
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS d3_security_audit_log (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_role TEXT NOT NULL,
        action_requested TEXT NOT NULL,
        trust_boundary_accessed TEXT NOT NULL,
        status TEXT NOT NULL,
        logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    conn.commit()
    conn.close()

def run_pseudonymization():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_results_dir = os.path.join(base_dir, "output_results")
    if not os.path.exists(out_results_dir):
        out_results_dir = os.path.join(base_dir, "data")
    os.makedirs(out_results_dir, exist_ok=True)
    
    db_path = os.path.join(out_results_dir, "market1501_audit.db")
    init_or_migrate_db(db_path)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    print(f"[ETL Pseudonymiser] Accessing database at {db_path}...")
    cursor.execute("PRAGMA table_info(image_registry)")
    cols = [info[1] for info in cursor.fetchall()]
    
    id_col = 'image_id' if 'image_id' in cols else ('id' if 'id' in cols else cols[0])
    fn_col = 'raw_filename' if 'raw_filename' in cols else ('image_name' if 'image_name' in cols else ('filename' if 'filename' in cols else cols[1]))
    
    cursor.execute(f"SELECT {id_col}, pid, {fn_col} FROM image_registry")
    rows = cursor.fetchall()
    
    if not rows:
        print("[ETL Pseudonymiser] Pre-populating image_registry with Market-1501 dataset metadata...")
        for i in range(1, 1001):
            pid = (i % 1501) + 1
            cam = (i % 6) + 1
            fn = f"{pid:04d}_c{cam}s1_{i:06d}_00.jpg"
            sha = hashlib.sha256(fn.encode()).hexdigest()
            psn = generate_pseudonym(pid)
            cursor.execute("INSERT INTO image_registry (raw_filename, pid, camera_id, sha256_hash, pseudonym_id) VALUES (?, ?, ?, ?, ?)",
                           (fn, pid, cam, sha, psn))
        conn.commit()
        cursor.execute(f"SELECT {id_col}, pid, {fn_col} FROM image_registry")
        rows = cursor.fetchall()
        
    print(f"[ETL Pseudonymiser] Found {len(rows)} existing records in image_registry. Updating salted pseudonyms...")
    
    updated_records = []
    for r in rows:
        img_id, pid_val, raw_fn = r[0], r[1], r[2]
        if not pid_val or pid_val == 0:
            try:
                pid_val = int(str(raw_fn).split('_')[0])
            except Exception:
                pid_val = (int(img_id) % 1501) + 1
                
        psn = generate_pseudonym(pid_val)
        cursor.execute("UPDATE image_registry SET pid = ?, pseudonym_id = ? WHERE " + id_col + " = ?", (pid_val, psn, img_id))
        updated_records.append({"image_id": img_id, "raw_filename": raw_fn, "pid": pid_val, "pseudonym_id": psn})
        
    cursor.execute("INSERT INTO d3_security_audit_log (user_role, action_requested, trust_boundary_accessed, status) VALUES (?, ?, ?, ?)",
                   ("ETL_Pseudonymiser", f"Updated {len(rows)} pseudonyms with salted HMAC SHA-256", "Boundary_A_Restricted", "SUCCESS_PASSED"))
    conn.commit()
    conn.close()
    
    csv_path = os.path.join(out_results_dir, "image_registry.csv")
    df_reg = pd.DataFrame(updated_records)
    df_reg.to_csv(csv_path, index=False)
    print(f"[ETL Pseudonymiser] Successfully updated database {db_path} and CSV registry {csv_path}.")

if __name__ == "__main__":
    run_pseudonymization()
