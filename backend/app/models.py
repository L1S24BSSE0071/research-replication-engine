from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey,
                        Index, Integer, String, Text, text)
from sqlalchemy.orm import relationship

from .database import Base


def _now():
    return datetime.now(timezone.utc)


class Paper(Base):
    __tablename__ = "papers"
    id = Column(Integer, primary_key=True)
    title = Column(String(512), default="Untitled paper")
    arxiv_id = Column(String(64), nullable=True)
    source = Column(String(32), default="text")  # text | arxiv | pdf | sample
    abstract = Column(Text, default="")
    full_text = Column(Text, default="")
    created_at = Column(DateTime, default=_now)
    claims = relationship("Claim", back_populates="paper", cascade="all, delete-orphan")


class Claim(Base):
    __tablename__ = "claims"
    id = Column(Integer, primary_key=True)
    paper_id = Column(Integer, ForeignKey("papers.id"), index=True)
    dataset = Column(String(256), default="")
    method = Column(String(256), default="")
    metric = Column(String(128), default="accuracy")
    reported_value = Column(Float, nullable=False)
    unit = Column(String(16), default="fraction")  # fraction | percent | raw
    conditions = Column(Text, default="")
    confidence = Column(Float, default=0.5)
    confirmed = Column(Boolean, default=False)
    source_text = Column(Text, default="")
    paper = relationship("Paper", back_populates="claims")
    artifacts = relationship("Artifact", back_populates="claim", cascade="all, delete-orphan")
    runs = relationship("Run", back_populates="claim", cascade="all, delete-orphan")


class Artifact(Base):
    __tablename__ = "artifacts"
    id = Column(Integer, primary_key=True)
    claim_id = Column(Integer, ForeignKey("claims.id"), index=True)
    kind = Column(String(32), default="code")  # code | dataset | model
    source = Column(String(64), default="")
    title = Column(String(512), default="")
    url = Column(String(1024), default="")
    description = Column(Text, default="")
    meta = Column(JSON, default=dict)
    claim = relationship("Claim", back_populates="artifacts")


class Run(Base):
    __tablename__ = "runs"
    # At most one active (queued/running) run per claim, enforced by
    # the database itself: the in-process locks in the routers cannot
    # stop two processes (or a race past the pre-check) queueing the
    # same claim twice. Terminal runs are unconstrained, so retries
    # and history accumulate freely. database._migrate_additive
    # creates the same index on pre-existing tables.
    __table_args__ = (
        Index("uq_runs_one_active_per_claim", "claim_id", unique=True,
              sqlite_where=text("status IN ('queued', 'running')"),
              postgresql_where=text("status IN ('queued', 'running')")),
    )
    id = Column(Integer, primary_key=True)
    claim_id = Column(Integer, ForeignKey("claims.id"), index=True)
    # queued | running | completed | failed | cancelled | not_reproducible
    status = Column(String(32), default="queued", index=True)
    experiment = Column(String(64), default="auto")   # legacy alias of mode
    mode = Column(String(32), default="auto")          # auto|author|reimplement|sample
    verdict = Column(String(64), default="")
    claimed_value = Column(Float, nullable=True)
    mean = Column(Float, nullable=True)
    std = Column(Float, nullable=True)
    ci_low = Column(Float, nullable=True)
    ci_high = Column(Float, nullable=True)
    results = Column(JSON, default=list)       # [{seed, value}]
    assumptions = Column(JSON, default=list)   # [str]
    environment = Column(JSON, default=dict)   # {dockerfile, requirements, executor...}
    config = Column(JSON, default=dict)        # seeds, timeout, docker, network...
    progress = Column(JSON, default=dict)      # {completed_seeds,total_seeds,current_seed,stage}
    logs = Column(Text, default="")
    notes = Column(Text, default="")
    cancel_requested = Column(Boolean, default=False)
    created_at = Column(DateTime, default=_now)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    claim = relationship("Claim", back_populates="runs")
