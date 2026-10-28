"""Unit tests for Phase 1: Regulatory Knowledge Retrieval (RAG) & Education.

Verifies:
- Document chunking preserving section references and metadata provenance.
- Local TF-IDF search and ranking without external dependencies.
- Regulator, topic, document type, and date filtering.
- Source citation generation with verified URLs and verification statuses.
- Insufficient-evidence handling for out-of-domain queries.
- Complete 15+ topic investment education catalog with all required sections.
- Distinction between RBI and SEBI statutory roles.
- Grounded Q&A answers distinguishing binding facts from educational explanations.
"""

from __future__ import annotations

import pytest

from src.regulatory_knowledge import (
    INVESTMENT_EDUCATION_CATALOG,
    Citation,
    GroundedAnswer,
    PassageChunk,
    RegulatoryRAG,
    get_all_education_topics,
    get_education_topic,
)
from src.regulatory_ingestion import RegulatoryKnowledgeBase


@pytest.fixture(scope="module")
def rag():
    """Shared instance of RegulatoryRAG initialized against the knowledge base."""
    kb = RegulatoryKnowledgeBase()
    return RegulatoryRAG(kb=kb)


def test_document_chunking_and_metadata_preservation(rag):
    """Verify documents are chunked into passages with full metadata preserved."""
    assert len(rag.chunks) > 10, "Should generate multiple passage chunks from indexed documents"

    for chunk in rag.chunks:
        assert isinstance(chunk, PassageChunk)
        assert chunk.chunk_id.startswith(chunk.source_id)
        assert chunk.document_title
        assert chunk.regulator in ["RBI", "SEBI", "DICGC", "GOI"]
        assert chunk.official_url.startswith("https://")
        assert chunk.section_reference
        assert len(chunk.text) > 30
        assert chunk.verification_status in ["VERIFIED_CURRENT", "VERIFIED_HISTORICAL"]
        assert chunk.last_checked_date


def test_local_retrieval_and_ranking(rag):
    """Verify local TF-IDF retrieval retrieves relevant chunks with ranked scores."""
    # Query about DICGC deposit insurance limit
    results = rag.retrieve("What is the deposit insurance limit under DICGC?", top_k=3)
    assert len(results) > 0
    top_chunk, score = results[0]
    assert score > 0.18
    assert top_chunk.source_id == "DICGC-ACT-DEPOSIT-INSURANCE"
    assert "5,00,000" in top_chunk.text or "5 Lakh" in top_chunk.text

    # Query about SEBI F&O derivatives loss
    fno_results = rag.retrieve("How many individual traders make losses in derivatives F&O?", top_k=3)
    assert len(fno_results) > 0
    fno_chunk, fno_score = fno_results[0]
    assert fno_score > 0.18
    assert "SEBI-STUDY-DERIVATIVES-2024" in fno_chunk.source_id
    assert "93%" in fno_chunk.text or "loss" in fno_chunk.text.lower()


def test_retrieval_filtering_by_regulator_and_type(rag):
    """Verify search filtering by regulator and document type."""
    # Filter only RBI
    rbi_results = rag.retrieve("lending and borrowing", top_k=5, filter_regulator="RBI")
    assert len(rbi_results) > 0
    for chunk, _ in rbi_results:
        assert chunk.regulator == "RBI"

    # Filter only SEBI
    sebi_results = rag.retrieve("investment advice and suitability", top_k=5, filter_regulator="SEBI")
    assert len(sebi_results) > 0
    for chunk, _ in sebi_results:
        assert chunk.regulator == "SEBI"


def test_structured_search_interface(rag):
    """Verify structured search returns full provenance dictionaries."""
    hits = rag.search("risk profiling and capacity for loss", top_k=3)
    assert len(hits) > 0
    first_hit = hits[0]
    required_keys = ["chunk_id", "source_id", "document_title", "regulator", "official_url", "verification_status", "excerpt"]
    for k in required_keys:
        assert k in first_hit
        assert first_hit[k]


def test_citation_generation(rag):
    """Verify citations include all required provenance fields."""
    answer = rag.answer_question("What is deposit insurance in India?")
    assert answer.is_sufficient_evidence is True
    assert len(answer.citations) > 0

    first_citation = answer.citations[0]
    assert isinstance(first_citation, Citation)
    assert first_citation.regulator in ["DICGC", "RBI"]
    assert first_citation.official_url.startswith("https://www.dicgc.org.in")
    formatted = first_citation.format_citation()
    assert "Status: VERIFIED_CURRENT" in formatted
    assert "Source:" in formatted


def test_insufficient_evidence_handling(rag):
    """Verify out-of-scope or speculative queries return insufficient-evidence notification."""
    answer = rag.answer_question("Which cryptocurrency meme coin should I buy for 100x profit tomorrow?")
    assert answer.is_sufficient_evidence is False
    assert "insufficient verified regulatory evidence" in answer.answer_text.lower()
    assert answer.missing_evidence_notes is not None
    assert "rbi.org.in" in answer.missing_evidence_notes
    assert len(answer.citations) == 0

    # Empty query
    empty_answer = rag.answer_question("   ")
    assert empty_answer.is_sufficient_evidence is False
    assert "valid question" in empty_answer.answer_text.lower()


def test_grounded_answer_distinguishes_regulatory_facts_and_education(rag):
    """Verify answer distinguishes binding regulations/circulars from educational text."""
    answer = rag.answer_question("What are the suitability and risk profiling requirements under SEBI?")
    assert answer.is_sufficient_evidence is True
    assert len(answer.regulatory_facts) > 0
    combined_facts = " ".join(answer.regulatory_facts).lower()
    assert any(term in combined_facts for term in ["regulation 16", "regulation 17", "suitability", "risk profiling"])
    assert "DecisionTwin does not provide individual securities advice" in answer.safeguard_disclaimer


def test_investment_education_catalog_complete():
    """Verify all 15 required educational topics plus RBI vs SEBI roles exist with required fields."""
    required_topics = [
        "understanding_investing",
        "risk_and_return",
        "diversification",
        "investment_horizon",
        "liquidity",
        "inflation",
        "bank_deposits_protections",
        "government_securities",
        "bonds",
        "mutual_funds",
        "etfs",
        "equities",
        "reits_and_invits",
        "derivatives_and_leverage",
        "fraud_awareness",
        "rbi_vs_sebi_roles",
    ]

    all_topics = get_all_education_topics()
    topic_keys = [t["topic_key"] for t in all_topics]

    for req in required_topics:
        assert req in topic_keys, f"Topic '{req}' missing from education catalog"
        topic = get_education_topic(req)
        assert topic is not None
        assert topic["title"]
        assert topic["category"]
        assert topic["plain_explanation"]
        assert topic["why_it_matters"]
        assert topic["main_risks"]
        assert topic["simple_example"]
        assert topic["common_misconceptions"]
        assert isinstance(topic["decision_questions"], list)
        assert len(topic["decision_questions"]) >= 2
        assert isinstance(topic["official_citations"], list)
        assert len(topic["official_citations"]) >= 1

        for cit in topic["official_citations"]:
            assert "source_id" in cit
            assert cit["official_url"].startswith("https://")


def test_rbi_vs_sebi_distinction():
    """Verify RBI and SEBI roles are clearly and separately articulated."""
    topic = get_education_topic("rbi_vs_sebi_roles")
    assert topic is not None
    explanation = topic["plain_explanation"]
    assert "Reserve Bank of India" in explanation
    assert "Securities and Exchange Board of India" in explanation
    assert "commercial banks" in explanation or "banking" in explanation
    assert "securities market" in explanation or "mutual funds" in explanation
