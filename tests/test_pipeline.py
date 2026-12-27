#!/usr/bin/env python3
"""
test_pipeline.py - Automated PyTest Integration Unit Tests
MAC5043 Data Management and Privacy Engineering
"""

import os
import sqlite3
import pytest

def test_database_structure():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "output_results"))
    db_path = os.path.join(base_dir, "market1501_audit.db")
    assert os.path.exists(db_path), f"Database missing at {db_path}"
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    assert "d1_image_registry" in tables or "image_registry" in tables
    assert "d3_security_audit_log" in tables or "evaluation_metrics" in tables
