"""DecisionTwin: Regulatory Knowledge Ingestion and Validation Engine.

Provides strict schema validation, duplicate detection, text extraction,
safe retrieval with error logging, and metadata indexing for official Indian
financial regulatory documents from RBI, SEBI, and DICGC.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple


class DocumentType(str, Enum):
    """Classification of regulatory and investor-facing content."""
    BINDING_REGULATION = "BINDING_REGULATION"
    DIRECTION_CIRCULAR = "DIRECTION_CIRCULAR"
    INVESTOR_EDUCATION = "INVESTOR_EDUCATION"
    GENERAL_EXPLANATORY = "GENERAL_EXPLANATORY"
    INTERNAL_SAFEGUARD = "INTERNAL_SAFEGUARD"


class VerificationStatus(str, Enum):
    """Explicit verification status of official sources and rules."""
    VERIFIED_CURRENT = "VERIFIED_CURRENT"
    VERIFIED_HISTORICAL = "VERIFIED_HISTORICAL"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"
    UNAVAILABLE = "UNAVAILABLE"
    SUPERSEDED = "SUPERSEDED"


class Regulator(str, Enum):
    """Designated official regulatory authorities."""
    RBI = "RBI"
    SEBI = "SEBI"
    DICGC = "DICGC"
    GOI = "GOI"


# Whitelisted official regulatory domain suffixes
OFFICIAL_DOMAINS = {
    "rbi.org.in",
    "sebi.gov.in",
    "investor.sebi.gov.in",
    "dicgc.org.in",
    "finmin.nic.in",
}


@dataclass
class SourceRecord:
    """Structured record for an official regulatory document."""
    document_id: str
    title: str
    regulator: Regulator
    document_type: DocumentType
    official_url: str
    publication_date: str  # YYYY-MM-DD
    last_checked_date: str  # YYYY-MM-DD
    verification_status: VerificationStatus
    relevant_topics: List[str]
    extracted_text_path: str
    applicable_limitations: str
    amendment_date: Optional[str] = None
    content_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["regulator"] = self.regulator.value
        data["document_type"] = self.document_type.value
        data["verification_status"] = self.verification_status.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SourceRecord:
        data_copy = dict(data)
        data_copy["regulator"] = Regulator(data_copy["regulator"])
        data_copy["document_type"] = DocumentType(data_copy["document_type"])
        data_copy["verification_status"] = VerificationStatus(data_copy["verification_status"])
        return cls(**data_copy)


@dataclass
class RegulatoryRule:
    """Traceable regulatory rule or internal application safeguard."""
    rule_id: str
    plain_language_description: str
    source_id: str
    supporting_section_reference: str
    regulatory_classification: DocumentType
    verification_status: VerificationStatus
    effective_status_notes: str
    application_behaviour: str
    test_cases: List[str]
    review_requirements: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["regulatory_classification"] = self.regulatory_classification.value
        data["verification_status"] = self.verification_status.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RegulatoryRule:
        data_copy = dict(data)
        data_copy["regulatory_classification"] = DocumentType(data_copy["regulatory_classification"])
        data_copy["verification_status"] = VerificationStatus(data_copy["verification_status"])
        return cls(**data_copy)


def validate_official_url(url: str) -> bool:
    """Verify that the URL belongs to an authoritative official regulatory domain."""
    if not url or not isinstance(url, str):
        return False
    domain_match = re.search(r"https?://([^/]+)", url.strip().lower())
    if not domain_match:
        return False
    host = domain_match.group(1).split(":")[0]
    return any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS)


def validate_date_string(date_str: Optional[str], field_name: str) -> None:
    """Ensure date is in YYYY-MM-DD format and not far in the future."""
    if date_str is None:
        return
    if not isinstance(date_str, str):
        raise ValueError(f"Field '{field_name}' must be a string, got {type(date_str)}")
    try:
        dt = datetime.date.fromisoformat(date_str)
    except ValueError as ex:
        raise ValueError(f"Field '{field_name}' has invalid date format '{date_str}', expected YYYY-MM-DD") from ex
    
    today = datetime.date.today()
    if dt > today + datetime.timedelta(days=365):
        raise ValueError(f"Field '{field_name}' date '{date_str}' cannot be in the distant future")


def validate_source_record(data: Dict[str, Any]) -> SourceRecord:
    """Strictly validate source record dictionary against schema rules."""
    required_fields = [
        "document_id",
        "title",
        "regulator",
        "document_type",
        "official_url",
        "publication_date",
        "last_checked_date",
        "verification_status",
        "relevant_topics",
        "extracted_text_path",
        "applicable_limitations",
    ]
    for rf in required_fields:
        if rf not in data or data[rf] is None or (isinstance(data[rf], str) and not data[rf].strip()):
            raise ValueError(f"Missing or empty required field: '{rf}'")

    doc_id = data["document_id"].strip()
    if not re.match(r"^[A-Z0-9_\-]+$", doc_id):
        raise ValueError(f"Invalid document_id format: '{doc_id}'. Must be uppercase alphanumeric, dashes or underscores.")

    try:
        regulator = Regulator(data["regulator"])
    except ValueError:
        valid_regs = [r.value for r in Regulator]
        raise ValueError(f"Invalid regulator '{data['regulator']}'. Must be one of {valid_regs}")

    try:
        doc_type = DocumentType(data["document_type"])
    except ValueError:
        valid_types = [t.value for t in DocumentType]
        raise ValueError(f"Invalid document_type '{data['document_type']}'. Must be one of {valid_types}")

    try:
        status = VerificationStatus(data["verification_status"])
    except ValueError:
        valid_status = [s.value for s in VerificationStatus]
        raise ValueError(f"Invalid verification_status '{data['verification_status']}'. Must be one of {valid_status}")

    url = data["official_url"].strip()
    if not validate_official_url(url):
        raise ValueError(
            f"Official URL '{url}' does not belong to an approved official regulatory domain ({OFFICIAL_DOMAINS})"
        )

    validate_date_string(data["publication_date"], "publication_date")
    validate_date_string(data["last_checked_date"], "last_checked_date")
    validate_date_string(data.get("amendment_date"), "amendment_date")

    topics = data["relevant_topics"]
    if not isinstance(topics, list) or len(topics) == 0:
        raise ValueError("Field 'relevant_topics' must be a non-empty list of strings")

    return SourceRecord(
        document_id=doc_id,
        title=data["title"].strip(),
        regulator=regulator,
        document_type=doc_type,
        official_url=url,
        publication_date=data["publication_date"],
        last_checked_date=data["last_checked_date"],
        verification_status=status,
        relevant_topics=[str(t).strip() for t in topics],
        extracted_text_path=data["extracted_text_path"].strip(),
        applicable_limitations=data["applicable_limitations"].strip(),
        amendment_date=data.get("amendment_date"),
        content_sha256=data.get("content_sha256"),
    )


def compute_content_sha256(content: str | bytes) -> str:
    """Compute standard SHA-256 hex digest for document content."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


class RegulatoryKnowledgeBase:
    """Local-first knowledge base manager for RBI and SEBI official records and rules."""

    def __init__(self, base_dir: Optional[Path] = None):
        if base_dir is None:
            self.base_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
        else:
            self.base_dir = Path(base_dir)

        self.index_file = self.base_dir / "regulatory_index.json"
        self.rules_file = self.base_dir / "regulatory_rules.json"
        self.errors_log_file = self.base_dir / "ingestion_errors.jsonl"
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create necessary directory structure."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "rbi").mkdir(exist_ok=True)
        (self.base_dir / "sebi").mkdir(exist_ok=True)
        (self.base_dir / "regulations").mkdir(exist_ok=True)
        (self.base_dir / "education").mkdir(exist_ok=True)
        (self.base_dir / "sources").mkdir(exist_ok=True)

    def log_ingestion_error(self, source_id: str, error_type: str, details: str) -> None:
        """Record an ingestion or retrieval error with timestamp."""
        record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_id": source_id,
            "error_type": error_type,
            "details": details,
        }
        with open(self.errors_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def load_index(self) -> Dict[str, Dict[str, Any]]:
        """Load regulatory index mapping doc_id -> record dict with resilient error handling."""
        if not self.index_file.exists():
            return {}
        try:
            with open(self.index_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    self.log_ingestion_error("INDEX", "MALFORMED_JSON", "Index is not a valid JSON dictionary")
                    return {}
                return data
        except Exception as ex:
            self.log_ingestion_error("INDEX", "LOAD_ERROR", str(ex))
            return {}

    def save_index(self, index_data: Dict[str, Dict[str, Any]]) -> None:
        """Atomically persist regulatory index."""
        temp_file = self.index_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        temp_file.replace(self.index_file)

    def load_rules(self) -> List[Dict[str, Any]]:
        """Load regulatory rules list with resilient error handling."""
        if not self.rules_file.exists():
            return []
        try:
            with open(self.rules_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, list):
                    self.log_ingestion_error("RULES", "MALFORMED_JSON", "Rules is not a valid JSON list")
                    return []
                return data
        except Exception as ex:
            self.log_ingestion_error("RULES", "LOAD_ERROR", str(ex))
            return []

    def save_rules(self, rules_data: List[Dict[str, Any]]) -> None:
        """Atomically persist regulatory rules."""
        temp_file = self.rules_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(rules_data, f, indent=2, ensure_ascii=False)
        temp_file.replace(self.rules_file)

    def ingest_document(
        self,
        record_dict: Dict[str, Any],
        raw_text: str,
        allow_overwrite_verified: bool = False,
    ) -> Tuple[bool, str]:
        """Ingest and validate an official source document.
        
        Guarantees:
        1. Strict schema & URL domain validation.
        2. Duplicate detection by ID and content hash.
        3. Prevents overwriting VERIFIED_CURRENT records with unverified content.
        4. Logs errors on failure.
        """
        try:
            record = validate_source_record(record_dict)
        except Exception as ex:
            doc_id = record_dict.get("document_id", "UNKNOWN")
            self.log_ingestion_error(doc_id, "VALIDATION_ERROR", str(ex))
            return False, f"Validation error: {ex}"

        cleaned_text = raw_text.strip()
        if not cleaned_text:
            self.log_ingestion_error(record.document_id, "EMPTY_CONTENT", "Document text content is empty")
            return False, "Document content is empty"

        content_hash = compute_content_sha256(cleaned_text)
        record.content_sha256 = content_hash

        current_index = self.load_index()

        # Check existing record
        if record.document_id in current_index:
            existing = current_index[record.document_id]
            # Duplicate check
            if existing.get("content_sha256") == content_hash:
                return True, f"Identical content already registered for {record.document_id}"

            # Overwrite protection: Cannot overwrite VERIFIED_CURRENT with unverified/review status
            if (
                existing.get("verification_status") == VerificationStatus.VERIFIED_CURRENT.value
                and record.verification_status != VerificationStatus.VERIFIED_CURRENT
                and not allow_overwrite_verified
            ):
                msg = f"Cannot overwrite VERIFIED_CURRENT record {record.document_id} with unverified status {record.verification_status.value}"
                self.log_ingestion_error(record.document_id, "OVERWRITE_REJECTED", msg)
                return False, msg

        # Write extracted text file
        target_path = self.base_dir / record.extracted_text_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)
        except Exception as ex:
            self.log_ingestion_error(record.document_id, "WRITE_ERROR", str(ex))
            return False, f"Failed to write text: {ex}"

        # Update index
        current_index[record.document_id] = record.to_dict()
        self.save_index(current_index)
        return True, f"Successfully ingested {record.document_id}"

    def register_rule(self, rule_dict: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate and register a traceable regulatory rule."""
        required = [
            "rule_id",
            "plain_language_description",
            "source_id",
            "supporting_section_reference",
            "regulatory_classification",
            "verification_status",
            "effective_status_notes",
            "application_behaviour",
            "test_cases",
            "review_requirements",
        ]
        for field_name in required:
            if field_name not in rule_dict or not str(rule_dict[field_name]).strip():
                return False, f"Missing rule field: '{field_name}'"

        # Validate source_id exists in index
        index = self.load_index()
        source_id = rule_dict["source_id"].strip()
        if source_id not in index:
            return False, f"Source ID '{source_id}' does not exist in regulatory index"

        try:
            rule = RegulatoryRule.from_dict(rule_dict)
        except Exception as ex:
            return False, f"Rule validation error: {ex}"

        rules = self.load_rules()
        updated = False
        for i, existing in enumerate(rules):
            if existing.get("rule_id") == rule.rule_id:
                rules[i] = rule.to_dict()
                updated = True
                break
        if not updated:
            rules.append(rule.to_dict())

        self.save_rules(rules)
        return True, f"Successfully registered rule {rule.rule_id}"

    def fetch_and_ingest_source(
        self,
        record_dict: Dict[str, Any],
        timeout: float = 5.0,
    ) -> Tuple[bool, str]:
        """Safely attempt to fetch content from an official URL with timeout and error handling.
        
        Guarantees:
        - Rejects non-official URLs before making network requests.
        - Catches network timeouts, HTTP errors, and socket errors without crashing.
        - Logs detailed error records to ingestion_errors.jsonl.
        """
        try:
            record = validate_source_record(record_dict)
        except Exception as ex:
            return False, f"Validation error: {ex}"

        req = urllib.request.Request(
            record.official_url,
            headers={"User-Agent": "DecisionTwin-RegulatoryIngestion/1.0 (+https://decisiontwin.local)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                content_bytes = response.read()
                raw_text = content_bytes.decode("utf-8", errors="replace")
                return self.ingest_document(record.to_dict(), raw_text)
        except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout, TimeoutError, Exception) as ex:
            err_msg = f"Network retrieval failure for {record.official_url}: {ex}"
            self.log_ingestion_error(record.document_id, "NETWORK_ERROR", err_msg)
            return False, err_msg
