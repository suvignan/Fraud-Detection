"""Neon (Postgres) through the SQLAlchemy ORM: the tables are Python classes.

Create the tables:   python -m fraud.api.db
Card numbers are NEVER stored: card_key = HMAC-SHA256(cc_num) from fraud.api.card_key.

Running totals instead of full history: one row per card + only the last 24 h of purchases.
That's all the 5 card features need, so storage stays tiny and each request is 2 small queries.
"""
import os
from datetime import datetime

from dotenv import load_dotenv
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Double,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from fraud.logger import get_logger

logger = get_logger(__name__)
load_dotenv()


SCHEMA = "fraud"     # this project's own schema in the shared Neon database (tickets, recsys, drift have theirs)


class Base(DeclarativeBase):
    """Every table class inherits from this; Base.metadata knows all of them, all in schema `fraud`."""
    metadata = MetaData(schema=SCHEMA)


class CardStats(Base):
    """ONE row per card: everything needed for count/average/time-since-last features."""
    __tablename__ = "card_stats"

    card_key: Mapped[str] = mapped_column(String(64), primary_key=True)   # HMAC of the card number
    txn_count: Mapped[int] = mapped_column(Integer)
    amt_total: Mapped[float] = mapped_column(Double)
    last_txn_time: Mapped[datetime] = mapped_column(DateTime)


class RecentTransaction(Base):
    """Only purchases from the card's last 24 h (older rows are deleted): for txn_count_24h."""
    __tablename__ = "recent_transactions"
    __table_args__ = (
        CheckConstraint("amt > 0", name="recent_amt_positive"),
        Index("idx_recent_card_time", "card_key", "txn_time"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    card_key: Mapped[str] = mapped_column(String(64))
    txn_time: Mapped[datetime] = mapped_column(DateTime)
    amt: Mapped[float] = mapped_column(Double)


class PredictionLog(Base):
    """Every prediction the API makes: the audit trail, and the input for drift monitoring later."""
    __tablename__ = "prediction_log"
    __table_args__ = (CheckConstraint("decision IN ('approve', 'review', 'flag')", name="decision_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    model_version: Mapped[str] = mapped_column(Text)
    card_key: Mapped[str] = mapped_column(String(64))
    txn_time: Mapped[datetime] = mapped_column(DateTime)
    amt: Mapped[float] = mapped_column(Double)
    category: Mapped[str] = mapped_column(Text)
    features: Mapped[dict] = mapped_column(JSONB)                 # the exact 9 model inputs, as JSON
    score: Mapped[float] = mapped_column(Double)
    decision: Mapped[str] = mapped_column(Text)
    guardrail: Mapped[str | None] = mapped_column(Text)            # the rule that sent it to review, if any
    true_label: Mapped[int | None] = mapped_column(SmallInteger)  # "| None" = may be empty (filled later)
    # Drift monitoring (Model Drift Day 11; the drift repo's src/drift/db.py adds these columns to existing tables):
    traffic: Mapped[str] = mapped_column(Text, server_default="live")   # live | replay: replays never mix with real rows
    label_arrived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # when true_label became known


def get_engine():
    """One engine per process: it holds a pool of open connections to Neon."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set in .env")
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)   # tell SQLAlchemy to use psycopg 3
    return create_engine(url, pool_pre_ping=True)   # pre_ping: Neon sleeps idle connections -> test before use


def create_tables(engine) -> None:
    """Create the schema and every table defined above that doesn't exist yet. Safe to repeat."""
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'))
    Base.metadata.create_all(engine)
    logger.info("Tables ready: %s", ", ".join(Base.metadata.tables))


if __name__ == "__main__":
    create_tables(get_engine())
