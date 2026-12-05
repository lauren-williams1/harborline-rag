"""Tests for harborline_rag.config.

Goal: prove that good config loads, env vars override defaults, secrets stay hidden,
and bad config fails at startup with a validation error instead of misbehaving later.
"""
import copy

import pytest
import yaml
from pydantic import ValidationError

from harborline_rag.config import DEFAULT_SETTINGS_PATH, PROJECT_ROOT, load_config

ENV_VARS = [
    "ANTHROPIC_API_KEY", "GENERATION_MODEL", "ROUTER_MODEL", "EMBEDDING_MODEL",
    "RERANK_MODEL", "FALLBACK_MODE", "LOG_DIR", "INDEX_DIR", "RELEASE_VERSION",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Start every test with none of our env vars set, so results are deterministic."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def load_default():
    return load_config(env_file=None)


def load_variant(tmp_path, mutate):
    """Copy the real settings.yaml, apply a change, write it to a temp file, load it."""
    data = yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    data = copy.deepcopy(data)
    mutate(data)
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path, env_file=None)


# ---------- happy path ----------
def test_real_settings_file_loads_and_validates():
    cfg = load_default()
    assert cfg.retrieval.allowed_status == ["current"]
    assert "internal" in cfg.retrieval.blocked_audience
    assert cfg.retrieval.rerank_top_n <= cfg.retrieval.vector_top_k
    assert "bereavement" in cfg.escalation.always_escalate_topics
    assert "ssn" in cfg.privacy.entities


def test_env_defaults_apply_when_nothing_is_set():
    cfg = load_default()
    assert cfg.env.fallback_mode is False
    assert cfg.env.release_version == "0.1.0"


# ---------- environment handling ----------
def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("FALLBACK_MODE", "true")
    monkeypatch.setenv("RELEASE_VERSION", "9.9.9")
    cfg = load_default()
    assert cfg.env.fallback_mode is True
    assert cfg.env.release_version == "9.9.9"


def test_api_key_is_hidden_in_repr_but_retrievable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret-123")
    cfg = load_default()
    assert "sk-test-secret-123" not in repr(cfg)
    assert "sk-test-secret-123" not in str(cfg)
    assert cfg.require_api_key() == "sk-test-secret-123"


def test_missing_api_key_fails_only_when_required():
    cfg = load_default()          # loading works without a key
    with pytest.raises(RuntimeError):
        cfg.require_api_key()     # using the key does not


def test_env_file_is_read(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GENERATION_MODEL=model-from-dotenv\n", encoding="utf-8")
    cfg = load_config(env_file=env_file)
    assert cfg.env.generation_model == "model-from-dotenv"


# ---------- invalid config must fail loudly ----------
def test_missing_settings_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml", env_file=None)


def test_non_mapping_yaml_raises(tmp_path):
    bad = tmp_path / "settings.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad, env_file=None)


def test_confidence_out_of_range_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["generation"].update(min_confidence=1.5))


def test_retrieval_score_out_of_range_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["retrieval"].update(min_retrieval_score=-0.1))


def test_rerank_larger_than_candidates_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["retrieval"].update(rerank_top_n=50))


def test_chunk_overlap_must_be_smaller_than_target(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["chunking"].update(overlap_tokens=400))


def test_typo_in_key_is_rejected_not_ignored(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["generation"].update(min_confidance=0.9))


def test_unknown_pii_entity_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["privacy"].update(entities=["ssn", "passport"]))


def test_empty_escalation_topics_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_variant(tmp_path, lambda d: d["escalation"].update(always_escalate_topics=[]))


# ---------- paths ----------
def test_resolve_path_is_anchored_to_project_root():
    cfg = load_default()
    assert cfg.resolve_path("data/raw") == PROJECT_ROOT / "data" / "raw"
    assert cfg.resolve_path("/tmp/x").as_posix() == "/tmp/x"
