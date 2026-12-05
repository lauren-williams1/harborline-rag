"""API tests. They use fallback mode, so they need no index and no model."""
import json

import pytest

from fastapi.testclient import TestClient

from harborline_rag.api import create_app
from harborline_rag.audit import AuditError, AuditLogger
from harborline_rag.config import load_config
from harborline_rag.pipeline import build_assistant


@pytest.fixture()
def cfg():
    return load_config(env_file=None)


def make_client(cfg, tmp_path, audit=None):
    audit = audit or AuditLogger(tmp_path, cfg.logging.include_fields, cfg.privacy.entities,
                                 cfg.privacy.allow_phone_numbers)
    assistant = build_assistant(cfg, fallback_mode=True, audit=audit)
    return TestClient(create_app(assistant=assistant))


def test_health(cfg, tmp_path):
    with make_client(cfg, tmp_path) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["fallback_mode"] is True


def test_chat_answers_and_writes_audit_record(cfg, tmp_path):
    with make_client(cfg, tmp_path) as client:
        r = client.post("/chat", json={"question": "What are your hours?"})
    body = r.json()
    assert r.status_code == 200 and body["route"] == "answer"
    assert len(list(tmp_path.glob("audit-*.jsonl"))) == 1


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x" * 2001}, {}])
def test_chat_rejects_bad_requests(cfg, tmp_path, payload):
    with make_client(cfg, tmp_path) as client:
        assert client.post("/chat", json=payload).status_code == 422


def test_sensitive_data_is_refused_and_not_logged(cfg, tmp_path):
    with make_client(cfg, tmp_path) as client:
        r = client.post("/chat", json={"question": "My SSN is 123-45-6789, am I a customer?"})
    assert r.json()["route"] == "refuse"
    logs = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("audit-*.jsonl"))
    assert "123-45-6789" not in logs


def test_stream_event_order(cfg, tmp_path):
    with make_client(cfg, tmp_path) as client:
        r = client.post("/chat/stream", json={"question": "What are your hours?"})
    events = [line.split(": ", 1)[1] for line in r.text.splitlines() if line.startswith("event: ")]
    assert events[0] == "meta" and events[-1] == "done" and "token" in events
    done = [json.loads(l.split(": ", 1)[1]) for l in r.text.splitlines() if l.startswith("data: ")][-1]
    assert "ttft_ms" in done and "within_ttft_budget" in done


def test_audit_failure_fails_closed(cfg, tmp_path):
    class BrokenAudit(AuditLogger):
        def write(self, record):
            raise AuditError("disk full")

    broken = BrokenAudit(tmp_path, cfg.logging.include_fields, cfg.privacy.entities)
    with make_client(cfg, tmp_path, audit=broken) as client:
        assert client.post("/chat", json={"question": "What are your hours?"}).status_code == 503
