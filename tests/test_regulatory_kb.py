"""Unit tests for Phase 1: Regulatory Knowledge Base & Ingestion Engine.

Verifies:
- Knowledge base directory structure and valid JSON indices.
- Official URL whitelist enforcement.
- Source record schema and enum validation.
- Document ingestion, duplicate detection, and overwrite protection.
- Missing source files, empty content, and malformed JSON recovery.
- Network failure handling with error logging.
- Regulatory rule mapping, source traceability, and classification separation.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest

from src.regulatory_ingestion import (
    DocumentType,
    RegulatoryKnowledgeBase,
    RegulatoryRule,
    Regulator,
    SourceRecord,
    VerificationStatus,
    compute_content_sha256,
    validate_official_url,
    validate_source_record,
)


@pytest.fixture
def temp_kb():
    """Create an isolated temporary regulatory knowledge base."""
    with tempfile.TemporaryDirectory() as tmpdir:
        kb = RegulatoryKnowledgeBase(base_dir=Path(tmpdir))
        yield kb


def test_kb_structure_exists():
    """Verify primary knowledge base directories and indices exist."""
    kb = RegulatoryKnowledgeBase()
    assert kb.base_dir.exists(), "Base knowledge_base/ directory must exist"
    assert (kb.base_dir / "rbi").exists()
    assert (kb.base_dir / "sebi").exists()
    assert (kb.base_dir / "sources").exists()
    assert (kb.base_dir / "regulations").exists()
    assert (kb.base_dir / "education").exists()
    assert kb.index_file.exists(), "regulatory_index.json must exist"
    assert kb.rules_file.exists(), "regulatory_rules.json must exist"


def test_official_url_validation():
    """Verify official domain whitelist enforcement."""
    assert validate_official_url("https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382")
    assert validate_official_url("https://rbi.org.in/FinancialEducation/")
    assert validate_official_url("https://www.sebi.gov.in/legal/regulations/jan-2013/")
    assert validate_official_url("https://investor.sebi.gov.in/investor-charter.html")
    assert validate_official_url("https://www.dicgc.org.in/FD_A-GuideToDepositInsurance.html")

    # Inadmissible domains
    assert not validate_official_url("https://unverified-blog.com/tips")
    assert not validate_official_url("https://telegram.me/stockcalls")
    assert not validate_official_url("ftp://sebi.gov.in")
    assert not validate_official_url("")
    assert not validate_official_url(None)  # type: ignore


def test_source_record_validation_success():
    """Verify schema validation for well-formed official records."""
    valid_data = {
        "document_id": "TEST-SEBI-REG-01",
        "title": "Test SEBI Regulation",
        "regulator": "SEBI",
        "document_type": "BINDING_REGULATION",
        "official_url": "https://www.sebi.gov.in/legal/test.html",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "VERIFIED_CURRENT",
        "relevant_topics": ["suitability", "risk profiling"],
        "extracted_text_path": "sebi/test.txt",
        "applicable_limitations": "Applicable to registered entities.",
    }
    record = validate_source_record(valid_data)
    assert record.document_id == "TEST-SEBI-REG-01"
    assert record.regulator == Regulator.SEBI
    assert record.document_type == DocumentType.BINDING_REGULATION
    assert record.verification_status == VerificationStatus.VERIFIED_CURRENT


def test_source_record_validation_invalid_url():
    """Verify rejection of source records with non-approved URLs."""
    invalid_data = {
        "document_id": "TEST-BLOG-01",
        "title": "Blog post",
        "regulator": "SEBI",
        "document_type": "GENERAL_EXPLANATORY",
        "official_url": "https://promotional-portal.com/tips",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "REQUIRES_REVIEW",
        "relevant_topics": ["tips"],
        "extracted_text_path": "sebi/test.txt",
        "applicable_limitations": "None",
    }
    with pytest.raises(ValueError, match="does not belong to an approved official regulatory domain"):
        validate_source_record(invalid_data)


def test_source_record_validation_missing_field():
    """Verify rejection when a mandatory schema field is omitted."""
    incomplete_data = {
        "document_id": "TEST-DOC-02",
        "title": "Incomplete record",
        "regulator": "RBI",
        "official_url": "https://www.rbi.org.in/test.html",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "VERIFIED_CURRENT",
        "relevant_topics": ["banking"],
        "extracted_text_path": "rbi/test.txt",
        "applicable_limitations": "Test",
    }
    with pytest.raises(ValueError, match="Missing or empty required field: 'document_type'"):
        validate_source_record(incomplete_data)


def test_source_record_validation_invalid_enum():
    """Verify rejection of invalid enum values."""
    bad_data = {
        "document_id": "TEST-DOC-03",
        "title": "Bad enum record",
        "regulator": "RBI",
        "document_type": "BINDING_REGULATION",
        "official_url": "https://www.rbi.org.in/test.html",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "INVALID_STATUS_VALUE",
        "relevant_topics": ["banking"],
        "extracted_text_path": "rbi/test.txt",
        "applicable_limitations": "Test",
    }
    with pytest.raises(ValueError, match="Invalid verification_status"):
        validate_source_record(bad_data)


def test_ingest_document_duplicate_and_overwrite_protection(temp_kb):
    """Verify duplicate detection and protection against overwriting verified records."""
    record = {
        "document_id": "TEST-RBI-01",
        "title": "Test RBI Notification",
        "regulator": "RBI",
        "document_type": "DIRECTION_CIRCULAR",
        "official_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=99999",
        "publication_date": "2023-05-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "VERIFIED_CURRENT",
        "relevant_topics": ["lending"],
        "extracted_text_path": "rbi/test_rbi_01.txt",
        "applicable_limitations": "Test limitation",
    }
    content = "Official circular text on digital lending requirements."
    ok, msg = temp_kb.ingest_document(record, content)
    assert ok is True
    assert (temp_kb.base_dir / "rbi/test_rbi_01.txt").read_text() == content

    # Duplicate submission
    ok_dup, msg_dup = temp_kb.ingest_document(record, content)
    assert ok_dup is True
    assert "Identical content already registered" in msg_dup

    # Reject unverified overwrite of VERIFIED_CURRENT
    unverified = dict(record)
    unverified["verification_status"] = "REQUIRES_REVIEW"
    ok_bad, msg_bad = temp_kb.ingest_document(unverified, "Different unverified content")
    assert ok_bad is False
    assert "Cannot overwrite VERIFIED_CURRENT" in msg_bad


def test_empty_content_rejected(temp_kb):
    """Verify empty document content is rejected and logged."""
    record = {
        "document_id": "TEST-EMPTY-01",
        "title": "Empty Document",
        "regulator": "RBI",
        "document_type": "INVESTOR_EDUCATION",
        "official_url": "https://www.rbi.org.in/empty.html",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "VERIFIED_CURRENT",
        "relevant_topics": ["general"],
        "extracted_text_path": "rbi/empty.txt",
        "applicable_limitations": "Test",
    }
    ok, msg = temp_kb.ingest_document(record, "    \n\t   ")
    assert ok is False
    assert "empty" in msg.lower()


def test_malformed_and_missing_json_handling(temp_kb):
    """Verify resilient recovery when index files are missing or contain malformed JSON."""
    # When file does not exist, return empty dict safely
    assert temp_kb.load_index() == {}
    assert temp_kb.load_rules() == []

    # Corrupt index file
    temp_kb.index_file.write_text("{This is not valid JSON!}")
    corrupted_data = temp_kb.load_index()
    assert corrupted_data == {}
    assert temp_kb.errors_log_file.exists()

    # Corrupt rules file
    temp_kb.rules_file.write_text("['incomplete list'")
    corrupted_rules = temp_kb.load_rules()
    assert corrupted_rules == []


def test_network_failure_handling(temp_kb):
    """Verify safe handling of unreachable network sources with error logging."""
    record = {
        "document_id": "TEST-NET-01",
        "title": "Network Test",
        "regulator": "RBI",
        "document_type": "DIRECTION_CIRCULAR",
        "official_url": "https://www.rbi.org.in/non_existent_page_timeout_test_404_url",
        "publication_date": "2023-01-01",
        "last_checked_date": "2026-10-28",
        "verification_status": "VERIFIED_CURRENT",
        "relevant_topics": ["test"],
        "extracted_text_path": "rbi/net_test.txt",
        "applicable_limitations": "Test",
    }
    # Attempt fetch with short timeout against mock/non-existent endpoint
    ok, msg = temp_kb.fetch_and_ingest_source(record, timeout=0.5)
    assert ok is False
    assert "Network retrieval failure" in msg
    assert temp_kb.errors_log_file.exists()


def test_regulatory_rule_mapping_and_traceability():
    """Verify rules map to official sources and distinguish legal mandates from internal safeguards."""
    kb = RegulatoryKnowledgeBase()
    index = kb.load_index()
    rules = kb.load_rules()

    assert len(index) >= 8
    assert len(rules) >= 8

    classifications = {r["regulatory_classification"] for r in rules}
    assert DocumentType.BINDING_REGULATION.value in classifications
    assert DocumentType.DIRECTION_CIRCULAR.value in classifications
    assert DocumentType.INTERNAL_SAFEGUARD.value in classifications

    for rule in rules:
        source_id = rule["source_id"]
        assert source_id in index, f"Rule {rule['rule_id']} missing source {source_id}"
        source = index[source_id]
        assert validate_official_url(source["official_url"])
        assert rule["verification_status"] == VerificationStatus.VERIFIED_CURRENT.value
        assert len(rule["test_cases"]) > 0
        assert rule["application_behaviour"]
