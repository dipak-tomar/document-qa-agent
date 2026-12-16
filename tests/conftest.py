from __future__ import annotations

from pathlib import Path

import pytest

from docagent.config import Settings
from docagent.service import DocAgentService

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def offline_settings(**overrides) -> Settings:
    # _env_file=None: tests never read a developer's local .env
    base = {"llm_provider": "offline", "embedding_provider": "hash", "store": "memory"}
    return Settings(_env_file=None, **{**base, **overrides})


@pytest.fixture
def settings() -> Settings:
    return offline_settings()


@pytest.fixture
def sample_bytes():
    def _read(name: str) -> bytes:
        return (SAMPLES / name).read_bytes()

    return _read


@pytest.fixture
def service(settings, sample_bytes) -> DocAgentService:
    svc = DocAgentService(settings)
    for name in ("halden_employee_handbook.pdf", "kestrel_k2_spec_sheet.pdf", "invoice_INV-2041.pdf"):
        svc.ingest(sample_bytes(name), name)
    return svc
