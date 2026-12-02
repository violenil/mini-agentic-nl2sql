import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def toy_db(tmp_path) -> Path:
    """A tiny BIRD-like database with messy values and a column name with spaces."""
    path = tmp_path / "toy" / "toy.sqlite"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE country (
            id INTEGER PRIMARY KEY,
            name TEXT -- full country name
        );
        CREATE TABLE player (
            id INTEGER PRIMARY KEY,
            name TEXT,
            country_id INTEGER REFERENCES country(id),
            `Salary (USD)` TEXT,
            height REAL
        );
        INSERT INTO country VALUES (1, 'France'), (2, 'Germany'), (3, 'Spain');
        INSERT INTO player VALUES
            (1, 'Ann', 1, '$1,000', 170.5),
            (2, 'Bob', 1, '$2,500', 180.0),
            (3, 'Cid', 2, '$900', 175.0),
            (4, 'Dee', 3, '$3,000', 165.0);
    """)
    conn.commit()
    conn.close()
    return path
