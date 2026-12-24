import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("DATABASE_URL", "sqlite:///./test-rre.db")

import pytest
from fastapi.testclient import TestClient

from app.database import Base, engine, init_db
from app.main import app


@pytest.fixture(scope="session")
def client():
    Base.metadata.drop_all(bind=engine)
    init_db()
    # Mutating requests require X-Requested-With (CSRF guard); the
    # shared client sends it like the real frontend does.  CSRF tests
    # build their own header-less client.
    with TestClient(app, headers={"X-Requested-With": "XMLHttpRequest"}) as c:
        yield c
