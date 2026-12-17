from sqlalchemy import Engine, create_engine

from app.models import Base


def create_db_engine(database_url: str) -> Engine:
    # FastAPI runs sync endpoints in a thread pool, so SQLite must allow other threads.
    engine = create_engine(database_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return engine
