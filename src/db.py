"""Step 1: connect to the live SS Dimri Postgres database and list its
tables, to confirm the connection works and see what's actually there
before writing any KPI logic."""
import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

def get_engine():
    return create_engine(DATABASE_URL)

def list_tables():
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        ))
        return [row[0] for row in result]

if __name__ == "__main__":
    tables = list_tables()
    print(f"Connected successfully. Found {len(tables)} tables:")
    for t in tables:
        print(" -", t)
