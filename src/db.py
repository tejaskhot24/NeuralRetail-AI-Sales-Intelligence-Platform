from os import getenv

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


DATABASE_URL = getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:12345@localhost:5432/neuralretail",
)


engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Yield a SQLAlchemy session for use in services and API dependencies."""

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create database tables from the ORM metadata."""

    from . import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    from sqlalchemy import text

    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            print("✅ PostgreSQL Connected Successfully!")
            print(result.fetchone()[0])
    except Exception as e:
        print("❌ Database Connection Failed")
        print(e)