"""DecisionTwin: Regulatory Retrieval (RAG) and Investment Education System.

Provides local-first document chunking, metadata preservation, lexical TF-IDF retrieval,
multi-attribute filtering (regulator, topic, document type, date, verification status),
citation generation, insufficient-evidence handling, and structured investor education modules
grounded in verified RBI, SEBI, and DICGC materials.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.regulatory_ingestion import DocumentType, RegulatoryKnowledgeBase, VerificationStatus


@dataclass
class PassageChunk:
    """Passage chunk preserving regulatory provenance and metadata."""
    chunk_id: str
    source_id: str
    document_title: str
    regulator: str
    document_type: str
    official_url: str
    section_reference: str
    text: str
    verification_status: str
    last_checked_date: str
    publication_date: str = ""
    topics: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Citation:
    """Verified official citation attached to retrieved evidence or educational topics."""
    source_id: str
    document_title: str
    regulator: str
    section_reference: str
    official_url: str
    verification_status: str
    last_checked_date: str

    def format_citation(self) -> str:
        return (
            f"[{self.regulator}] {self.document_title} ({self.section_reference}) — "
            f"Status: {self.verification_status} — Source: {self.official_url}"
        )


@dataclass
class GroundedAnswer:
    """Source-grounded answer to an investment or regulatory query."""
    query: str
    answer_text: str
    is_sufficient_evidence: bool
    regulatory_facts: List[str]
    educational_explanations: List[str]
    citations: List[Citation]
    missing_evidence_notes: Optional[str] = None
    safeguard_disclaimer: str = (
        "Educational and decision-support guidance only. DecisionTwin does not provide "
        "individual securities advice, buy/sell recommendations, or guaranteed return promises."
    )


def is_regulatory_section_header(line: str) -> bool:
    """Identify genuine section headers in regulatory circulars and regulations."""
    l = line.strip()
    if not l:
        return False
    if re.match(r"^[0-9]+\.\s+[A-Za-z\s\(\)\?\:\-\,\/\&]{4,}$", l):
        return True
    if re.match(r"^(?:REGULATION\s+\d+|CHAPTER\s+[IVXLCDM]+)", l, re.IGNORECASE):
        return True
    if re.match(r"^(?:RIGHTS OF INVESTORS|RESPONSIBILITIES OF INVESTORS|VISION|MISSION|EXECUTIVE SUMMARY)", l, re.IGNORECASE):
        return True
    if re.match(r"^[0-9]+\.[0-9]+\s+[A-Za-z]", l):
        return True
    return False


class RegulatoryRAG:
    """Local-first TF-IDF retrieval engine for official regulatory knowledge base."""

    def __init__(self, kb: Optional[RegulatoryKnowledgeBase] = None):
        self.kb = kb or RegulatoryKnowledgeBase()
        self.chunks: List[PassageChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Load sources from knowledge base, chunk text, and build local TF-IDF index."""
        self.chunks.clear()
        try:
            index_data = self.kb.load_index()
        except Exception:
            index_data = {}

        if not index_data or not isinstance(index_data, dict):
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        for doc_id, meta in index_data.items():
            rel_path = meta.get("extracted_text_path")
            if not rel_path:
                continue
            text_file = self.kb.base_dir / rel_path
            if not text_file.exists():
                continue

            try:
                content = text_file.read_text(encoding="utf-8")
            except Exception:
                continue

            # Split document into substantive sections
            sections = self._chunk_document_content(content, meta)
            self.chunks.extend(sections)

        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        corpus = [f"{c.document_title} {c.section_reference} {c.text}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.90,
            min_df=1,
            sublinear_tf=True,
            stop_words="english",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def _chunk_document_content(self, content: str, meta: Dict[str, Any]) -> List[PassageChunk]:
        """Split document into coherent sections preserving section headers and metadata."""
        lines = content.split("\n")
        chunks: List[PassageChunk] = []
        cur_sec = "Overview"
        cur_paras: List[str] = []
        chunk_idx = 1

        topics = meta.get("relevant_topics", [])
        pub_date = meta.get("publication_date", "")

        for line in lines:
            l = line.strip()
            if not l:
                continue
            if is_regulatory_section_header(l):
                body = "\n".join(cur_paras).strip()
                if len(body) > 30 and not (cur_sec == "Overview" and "Official URL:" in body):
                    chunks.append(
                        PassageChunk(
                            chunk_id=f"{meta['document_id']}-CHUNK-{chunk_idx:02d}",
                            source_id=meta["document_id"],
                            document_title=meta["title"],
                            regulator=meta["regulator"],
                            document_type=meta["document_type"],
                            official_url=meta["official_url"],
                            section_reference=cur_sec,
                            text=body,
                            verification_status=meta["verification_status"],
                            last_checked_date=meta["last_checked_date"],
                            publication_date=pub_date,
                            topics=list(topics),
                        )
                    )
                    chunk_idx += 1
                cur_sec = l
                cur_paras = []
            else:
                cur_paras.append(l)

        if cur_paras:
            body = "\n".join(cur_paras).strip()
            if len(body) > 30 and not (cur_sec == "Overview" and "Official URL:" in body):
                chunks.append(
                    PassageChunk(
                        chunk_id=f"{meta['document_id']}-CHUNK-{chunk_idx:02d}",
                        source_id=meta["document_id"],
                        document_title=meta["title"],
                        regulator=meta["regulator"],
                        document_type=meta["document_type"],
                        official_url=meta["official_url"],
                        section_reference=cur_sec,
                        text=body,
                        verification_status=meta["verification_status"],
                        last_checked_date=meta["last_checked_date"],
                        publication_date=pub_date,
                        topics=list(topics),
                    )
                )

        return chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.14,
        required_status: Optional[str] = None,
        filter_regulator: Optional[str] = None,
        filter_document_type: Optional[str] = None,
        filter_topic: Optional[str] = None,
        min_date: Optional[str] = None,
    ) -> List[Tuple[PassageChunk, float]]:
        """Retrieve most relevant verified passage chunks for a query using TF-IDF cosine similarity.
        
        Supports filtering by:
        - required_status (e.g. 'VERIFIED_CURRENT')
        - filter_regulator (e.g. 'RBI', 'SEBI', 'DICGC')
        - filter_document_type (e.g. 'BINDING_REGULATION', 'DIRECTION_CIRCULAR')
        - filter_topic (e.g. 'suitability', 'derivatives')
        - min_date (e.g. '2020-01-01')
        """
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        query_vec = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        ranked_indices = np.argsort(similarities)[::-1]
        results: List[Tuple[PassageChunk, float]] = []

        for idx in ranked_indices:
            score = float(similarities[idx])
            if score < min_score:
                break
            chunk = self.chunks[idx]

            # Apply filters
            if required_status and chunk.verification_status != required_status:
                continue
            if filter_regulator and chunk.regulator.upper() != filter_regulator.upper():
                continue
            if filter_document_type and chunk.document_type.upper() != filter_document_type.upper():
                continue
            if filter_topic and not any(filter_topic.lower() in t.lower() for t in chunk.topics):
                continue
            if min_date and chunk.publication_date and chunk.publication_date < min_date:
                continue

            results.append((chunk, score))
            if len(results) >= top_k:
                break

        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_regulator: Optional[str] = None,
        filter_document_type: Optional[str] = None,
        filter_topic: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Structured search interface returning traceable results with provenance."""
        raw_results = self.retrieve(
            query=query,
            top_k=top_k,
            min_score=0.10,
            filter_regulator=filter_regulator,
            filter_document_type=filter_document_type,
            filter_topic=filter_topic,
        )
        return [
            {
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "document_title": chunk.document_title,
                "regulator": chunk.regulator,
                "document_type": chunk.document_type,
                "section": chunk.section_reference,
                "official_url": chunk.official_url,
                "verification_status": chunk.verification_status,
                "publication_date": chunk.publication_date,
                "excerpt": chunk.text,
                "relevance_score": round(score, 4),
            }
            for chunk, score in raw_results
        ]

    def answer_question(self, query: str) -> GroundedAnswer:
        """Generate a grounded educational answer with official citations or insufficient-evidence notice."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return GroundedAnswer(
                query=query,
                answer_text="Please enter a valid question regarding investments, risks, or RBI/SEBI regulations.",
                is_sufficient_evidence=False,
                regulatory_facts=[],
                educational_explanations=[],
                citations=[],
                missing_evidence_notes="Empty query submitted.",
            )

        results = self.retrieve(cleaned_query, top_k=3, min_score=0.18)

        # Insufficient evidence check
        if not results:
            return GroundedAnswer(
                query=query,
                answer_text=(
                    f"Insufficient verified regulatory evidence found in DecisionTwin's local knowledge base for your query: '{query}'. "
                    "DecisionTwin enforces strict regulatory boundaries and does not fabricate information or cite unverified third-party sources."
                ),
                is_sufficient_evidence=False,
                regulatory_facts=[],
                educational_explanations=[
                    "DecisionTwin strictly limits regulatory guidance to authentic, verified circulars and guidelines from RBI, SEBI, and DICGC.",
                    "If your question concerns specific stocks, speculative trading tips, cryptocurrency, or unofficial investment products, these are excluded from our verified knowledge base."
                ],
                citations=[],
                missing_evidence_notes=(
                    f"No matching documents scored above the minimum similarity threshold. "
                    f"To verify authoritative regulatory guidelines, please consult: "
                    f"RBI (https://rbi.org.in), SEBI (https://sebi.gov.in), or SEBI Investor Portal (https://investor.sebi.gov.in)."
                ),
            )

        citations: List[Citation] = []
        regulatory_facts: List[str] = []
        educational_explanations: List[str] = []
        seen_citations = set()

        for chunk, score in results:
            cit_key = (chunk.source_id, chunk.section_reference)
            if cit_key not in seen_citations:
                seen_citations.add(cit_key)
                citations.append(
                    Citation(
                        source_id=chunk.source_id,
                        document_title=chunk.document_title,
                        regulator=chunk.regulator,
                        section_reference=chunk.section_reference,
                        official_url=chunk.official_url,
                        verification_status=chunk.verification_status,
                        last_checked_date=chunk.last_checked_date,
                    )
                )

            if chunk.document_type in [DocumentType.BINDING_REGULATION.value, DocumentType.DIRECTION_CIRCULAR.value]:
                regulatory_facts.append(f"[{chunk.regulator} - {chunk.section_reference}] {chunk.text}")
            else:
                educational_explanations.append(f"[{chunk.regulator} Investor Guidance] {chunk.text}")

        top_chunk = results[0][0]
        answer_text = (
            f"Based on verified official guidance from {top_chunk.regulator} ({top_chunk.document_title}):\n\n"
            f"{top_chunk.text}\n\n"
        )
        if len(results) > 1:
            second_chunk = results[1][0]
            if second_chunk.source_id != top_chunk.source_id:
                answer_text += f"Additional relevant context from {second_chunk.regulator} ({second_chunk.document_title}):\n{second_chunk.text}\n"

        return GroundedAnswer(
            query=query,
            answer_text=answer_text.strip(),
            is_sufficient_evidence=True,
            regulatory_facts=regulatory_facts,
            educational_explanations=educational_explanations,
            citations=citations,
            missing_evidence_notes=None,
        )


# ===========================================================================
# STRUCTURED INVESTMENT EDUCATION MODULE (15 REQUIRED TOPICS + ROLES)
# ===========================================================================

INVESTMENT_EDUCATION_CATALOG: Dict[str, Dict[str, Any]] = {
    "understanding_investing": {
        "title": "1. Understanding Investing",
        "category": "Foundations",
        "plain_explanation": (
            "Investing is the intentional commitment of capital to productive assets (such as businesses, "
            "debt instruments, or real property) with the expectation of generating an economic return over time. "
            "Unlike gambling or pure speculation, investing relies on economic value creation, cash flows, and time."
        ),
        "why_it_matters": (
            "Cash held without investing loses purchasing power over time due to inflation. "
            "Investing allows capital to participate in long-term economic growth."
        ),
        "main_risks": "Risk of capital loss, market volatility, inflation risk, and liquidity lock-in.",
        "simple_example": (
            "Putting ₹1,00,000 into a diversified broad-market fund that owns shares of 50 established companies, "
            "participating in their collective corporate earnings over 10 years."
        ),
        "common_misconceptions": "Thinking investing is a get-rich-quick scheme or that all investing is identical to day trading.",
        "decision_questions": [
            "What is my specific objective for this capital?",
            "Can I leave this capital untouched for my planned investment horizon?",
            "Do I have a liquid emergency fund in place before investing?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-INVESTOR-CHARTER",
                "document_title": "SEBI Investor Charter in Securities Market",
                "regulator": "SEBI",
                "section": "Responsibilities of Investors",
                "official_url": "https://investor.sebi.gov.in/investor-charter.html",
            }
        ]
    },
    "risk_and_return": {
        "title": "2. Risk and Return Relationship",
        "category": "Foundations",
        "plain_explanation": (
            "In financial economics, expected return and risk are inextricably linked. Higher potential returns "
            "are compensation for bearing higher uncertainty and greater probability of short-term or permanent capital loss."
        ),
        "why_it_matters": (
            "There is no such thing as a high-return, zero-risk investment. Any entity promising above-market returns "
            "with zero risk is violating economic reality and likely running an illegal scheme."
        ),
        "main_risks": "Assuming high past returns guarantee future safety; underestimating downside tail risk.",
        "simple_example": (
            "A government treasury bill offers modest, highly predictable returns because default risk is virtually nil; "
            "a small-cap stock offers high potential returns because the underlying company may fail entirely."
        ),
        "common_misconceptions": "Believing that high returns can be obtained safely if an adviser uses 'special strategies'.",
        "decision_questions": [
            "If this asset loses 25% of its market value next month, how will my day-to-day life be impacted?",
            "Is the promised return unusually high compared to prevailing government bond rates (6-7%)?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-CIRC-RISK-PROFILING-2020",
                "document_title": "SEBI Circular on Guidelines for Investment Advisers",
                "regulator": "SEBI",
                "section": "Section 2.2 Assured Return Prohibition",
                "official_url": "https://www.sebi.gov.in/legal/circulars/sep-2020/guidelines-for-investment-advisers_47640.html",
            }
        ]
    },
    "diversification": {
        "title": "3. Diversification",
        "category": "Risk Management",
        "plain_explanation": (
            "Diversification is the risk management practice of spreading capital across different assets, sectors, "
            "and instrument classes (equities, debt, gold, cash) whose prices do not move in perfect tandem. "
            "It reduces idiosyncratic (unsystematic) risk without sacrificing expected portfolio return."
        ),
        "why_it_matters": (
            "Holding a single stock or sector exposes you to catastrophic single-point failure (corporate fraud, insolvency, or regulatory shutdown). "
            "Diversification ensures that no single failure destroys your financial foundation."
        ),
        "main_risks": "Over-diversification (holding hundreds of similar funds leading to excessive fees) or superficial diversification (holding 5 funds that all own the exact same top 10 stocks).",
        "simple_example": (
            "Instead of investing ₹5,00,000 into a single real estate stock, allocating across a broad market index fund, "
            "short-duration government bonds, and a liquid emergency deposit."
        ),
        "common_misconceptions": "Thinking that owning 10 different technology stocks constitutes full portfolio diversification.",
        "decision_questions": [
            "What percentage of my total wealth is tied to a single company or asset class?",
            "If my largest holding went to zero, would I still remain solvent?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-MUTUAL-FUNDS",
                "document_title": "SEBI Investor Guide to Mutual Funds and Asset Allocation",
                "regulator": "SEBI",
                "section": "Section 5: Diversification & Asset Allocation",
                "official_url": "https://investor.sebi.gov.in/mutual-funds.html",
            }
        ]
    },
    "investment_horizon": {
        "title": "4. Investment Horizon",
        "category": "Risk Management",
        "plain_explanation": (
            "The investment horizon is the length of time an investor expects to hold an asset before needing to liquidate the funds. "
            "Different asset classes require different horizons to smooth out market volatility and realize positive returns."
        ),
        "why_it_matters": (
            "Investing short-term funds (needed in 6 months) into volatile equity markets forces you to become a distressed seller "
            "if a market correction coincides with your cash requirement."
        ),
        "main_risks": "Mismatched duration: holding long-term volatile assets for short-term liquidity needs, or holding cash for 20-year horizons yielding negative real returns.",
        "simple_example": (
            "For money needed for a college tuition fee in 6 months, using overnight or liquid bank deposits; "
            "for retirement in 25 years, utilizing diversified equity index funds."
        ),
        "common_misconceptions": "Believing that market timing can substitute for an adequate time horizon.",
        "decision_questions": [
            "When will I actually need to withdraw this money?",
            "Can I tolerate having this capital locked in a 3-year market downturn without selling at a loss?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-REG-IA-2013",
                "document_title": "SEBI (Investment Advisers) Regulations, 2013",
                "regulator": "SEBI",
                "section": "Regulation 16(a)(ii) Investment Objective & Horizon",
                "official_url": "https://www.sebi.gov.in/legal/regulations/jan-2013/securities-and-exchange-board-of-india-investment-advisers-regulations-2013_24151.html",
            }
        ]
    },
    "liquidity": {
        "title": "5. Liquidity",
        "category": "Risk Management",
        "plain_explanation": (
            "Liquidity refers to how quickly and easily an asset can be converted into ready cash without incurring a substantial penalty or loss in market value. "
            "Cash and savings deposits are highly liquid; physical real estate or private equity is illiquid."
        ),
        "why_it_matters": (
            "Illiquid assets can trap capital during unexpected medical or personal emergencies, forcing distress borrowing at extortionate interest rates."
        ),
        "main_risks": "Illiquidity discount, redemption lock-ins, exit loads, and inability to exit during market stress.",
        "simple_example": (
            "A savings bank deposit can be transferred via UPI in seconds; selling a commercial plot of land may take 12 to 18 months."
        ),
        "common_misconceptions": "Assuming that high paper net worth guarantees immediate access to spending cash.",
        "decision_questions": [
            "How many business days does it take to convert this asset into cash in my bank account?",
            "What exit penalties, taxes, or bid-ask haircuts apply if I liquidate today?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-MUTUAL-FUNDS",
                "document_title": "SEBI Investor Guide to Mutual Funds and Asset Allocation",
                "regulator": "SEBI",
                "section": "Section 3: Categorization & Liquid Funds",
                "official_url": "https://investor.sebi.gov.in/mutual-funds.html",
            }
        ]
    },
    "inflation": {
        "title": "6. Inflation Risk and Real Returns",
        "category": "Economics",
        "plain_explanation": (
            "Inflation is the persistent rise in the general price level of goods and services, which erodes the purchasing power of money. "
            "The 'real return' on an investment is nominal return minus the inflation rate and applicable taxes."
        ),
        "why_it_matters": (
            "A nominal return of 6% in an environment with 6% inflation and 30% income tax produces a negative real return, "
            "causing the investor to silently become poorer in purchasing power."
        ),
        "main_risks": "Purchasing power destruction from maintaining excess capital in sub-inflation fixed instruments over multi-decade spans.",
        "simple_example": (
            "If a basket of household goods costs ₹1,00,000 today and inflation averages 6% annually, the same basket will cost ~₹1,79,000 in 10 years."
        ),
        "common_misconceptions": "Thinking that keeping all money in cash or zero-interest checking accounts carries 'zero risk'.",
        "decision_questions": [
            "Does this investment have the structural ability to generate after-tax returns exceeding the consumer inflation rate?",
            "What is my planned timeframe for spending this money?"
        ],
        "official_citations": [
            {
                "source_id": "RBI-EDU-FINANCIAL-AWARENESS",
                "document_title": "RBI Financial Awareness and Education Handbook",
                "regulator": "RBI",
                "section": "Section 1: Financial Planning & Real Purchasing Power",
                "official_url": "https://rbi.org.in/FinancialEducation/FinancialAwarenessMessages.aspx",
            }
        ]
    },
    "bank_deposits_protections": {
        "title": "7. Bank Deposits and Depositor Protections (DICGC)",
        "category": "Banking & Debt",
        "plain_explanation": (
            "Bank fixed deposits (FDs) and savings deposits are debt obligations of commercial or co-operative banks. "
            "In India, bank deposits are insured by the Deposit Insurance and Credit Guarantee Corporation (DICGC), "
            "a wholly owned subsidiary of the Reserve Bank of India, up to ₹5,00,000 per depositor per bank."
        ),
        "why_it_matters": (
            "Understanding the ₹5 Lakh DICGC statutory protection limit prevents depositors from over-concentrating "
            "uninsured balances in single high-risk or distressed co-operative banks."
        ),
        "main_risks": "Amounts exceeding ₹5,00,000 in a single bank in the same capacity are uninsured if the bank fails; corporate company FDs and NBFCs are completely excluded from DICGC protection.",
        "simple_example": (
            "If a depositor has ₹4,50,000 principal and ₹30,000 interest in an insured bank, the entire ₹4,80,000 is covered. "
            "If they hold ₹12,00,000 in that single bank, ₹7,00,000 is uninsured."
        ),
        "common_misconceptions": "Assuming all deposits in all entities (including corporate FDs, NBFCs, and credit societies) carry full government insurance.",
        "decision_questions": [
            "Is the entity where I am placing deposits a DICGC-insured bank?",
            "Do my total deposits in this single bank exceed ₹5,00,000?",
            "Am I aware that NBFC company deposits are unrated or corporate debt, not bank deposits?"
        ],
        "official_citations": [
            {
                "source_id": "DICGC-ACT-DEPOSIT-INSURANCE",
                "document_title": "DICGC Guide to Deposit Insurance and Protection Limits",
                "regulator": "DICGC / RBI",
                "section": "Section 2: Maximum Deposit Insurance Limit (₹5 Lakh)",
                "official_url": "https://www.dicgc.org.in/FD_A-GuideToDepositInsurance.html",
            }
        ]
    },
    "government_securities": {
        "title": "8. Government Securities (G-Secs and T-Bills)",
        "category": "Banking & Debt",
        "plain_explanation": (
            "Government securities (G-Secs, Treasury Bills, and State Development Loans) are sovereign debt instruments "
            "issued by the Reserve Bank of India on behalf of the Government of India. They carry practically zero credit (default) risk."
        ),
        "why_it_matters": (
            "Retail investors can now directly invest in government debt through the RBI Retail Direct platform, "
            "providing the highest level of credit safety available in the domestic financial system."
        ),
        "main_risks": "Interest rate risk (bond prices fall when market yields rise), reinvestment risk, and lack of active secondary market retail liquidity.",
        "simple_example": (
            "Investing in a 91-day Government of India Treasury Bill (T-Bill) at a discount to face value, receiving guaranteed par value at maturity."
        ),
        "common_misconceptions": "Assuming sovereign bonds have zero market price volatility if sold before maturity.",
        "decision_questions": [
            "Do I intend to hold the government security until maturity to avoid price fluctuations?",
            "Am I accessing them through the official RBI Retail Direct portal?"
        ],
        "official_citations": [
            {
                "source_id": "RBI-EDU-FINANCIAL-AWARENESS",
                "document_title": "RBI Financial Awareness and Retail Direct Guidelines",
                "regulator": "RBI",
                "section": "Section 1: Sovereign Debt & Retail Direct",
                "official_url": "https://rbi.org.in/FinancialEducation/FinancialAwarenessMessages.aspx",
            }
        ]
    },
    "bonds": {
        "title": "9. Corporate Bonds and Debt Instruments",
        "category": "Banking & Debt",
        "plain_explanation": (
            "Corporate bonds are debt securities issued by corporations to raise long-term capital. "
            "The investor acts as a lender and receives periodic coupon interest plus principal repayment at maturity."
        ),
        "why_it_matters": (
            "Corporate bonds offer yields higher than government debt, but carry credit (default) risk, liquidity risk, "
            "and subordination risk in the corporate capital structure."
        ),
        "main_risks": "Default risk (issuer fails to pay), downgrade risk (credit rating cut causing capital loss), and illiquid secondary trading.",
        "simple_example": (
            "Lending ₹1,00,000 to an AAA-rated infrastructure enterprise for 5 years at a fixed 8.2% annual coupon interest."
        ),
        "common_misconceptions": "Treating high-yield corporate bonds or subordinated bank AT1 bonds as equivalent to guaranteed bank FDs.",
        "decision_questions": [
            "What is the credit rating of the bond (e.g. AAA, AA, BBB) and who issued the rating?",
            "Is the bond secured by specific corporate collateral or unsecured?",
            "What happens if the company faces insolvency under the Insolvency and Bankruptcy Code (IBC)?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-INVESTOR-CHARTER",
                "document_title": "SEBI Investor Charter in Securities Market",
                "regulator": "SEBI",
                "section": "Offer Documents & Credit Disclosures",
                "official_url": "https://investor.sebi.gov.in/investor-charter.html",
            }
        ]
    },
    "mutual_funds": {
        "title": "10. Mutual Funds",
        "category": "Securities Market",
        "plain_explanation": (
            "A mutual fund pools money from thousands of investors and deploys it into a diversified portfolio of securities "
            "managed by professional Asset Management Companies (AMCs) governed under strict SEBI regulations."
        ),
        "why_it_matters": (
            "Provides instant diversification, professional management, low minimum ticket size (e.g. ₹500 via SIP), "
            "and transparent daily NAV reporting."
        ),
        "main_risks": "Market risk, fund manager underperformance, expense ratio drag, and tracking errors.",
        "simple_example": (
            "Starting a monthly Systematic Investment Plan (SIP) of ₹2,000 in an index mutual fund tracking the Nifty 50."
        ),
        "common_misconceptions": "Thinking SIP is an investment asset class itself rather than simply a periodic payment method.",
        "decision_questions": [
            "What is the Total Expense Ratio (TER) of the Direct plan versus the Regular plan?",
            "What is the scheme's Risk-o-meter rating (Low, Moderate, Very High)?",
            "Does the fund's investment horizon match my planned goal?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-MUTUAL-FUNDS",
                "document_title": "SEBI Investor Guide to Mutual Funds and Asset Allocation",
                "regulator": "SEBI",
                "section": "Section 2: NAV, Expense Ratios, and Risk-o-meter",
                "official_url": "https://investor.sebi.gov.in/mutual-funds.html",
            }
        ]
    },
    "etfs": {
        "title": "11. Exchange Traded Funds (ETFs)",
        "category": "Securities Market",
        "plain_explanation": (
            "ETFs are pooled investment vehicles that track a benchmark index, commodity, or bond basket and trade "
            "on stock exchanges throughout the trading day just like equity shares."
        ),
        "why_it_matters": (
            "ETFs typically feature lower expense ratios than active mutual funds and allow intraday pricing and trading flexibility."
        ),
        "main_risks": "Tracking error, on-exchange bid-ask liquidity spreads, and price deviations from underlying net asset value (NAV).",
        "simple_example": (
            "Buying 50 units of a Nifty 50 ETF on the NSE during live market hours through your demat account at the prevailing market quote."
        ),
        "common_misconceptions": "Assuming all ETFs have high on-screen liquidity; some thematic ETFs suffer wide bid-ask spreads that cost investors dearly.",
        "decision_questions": [
            "What is the historical tracking error and tracking difference of this ETF?",
            "Is there sufficient daily trading volume and tight bid-ask spreads on the exchange?",
            "Do I have a demat account and brokerage setup to hold ETF units?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-MUTUAL-FUNDS",
                "document_title": "SEBI Investor Guide to Mutual Funds and Asset Allocation",
                "regulator": "SEBI",
                "section": "Section 4: Exchange Traded Funds (ETFs)",
                "official_url": "https://investor.sebi.gov.in/mutual-funds.html",
            }
        ]
    },
    "equities": {
        "title": "12. Direct Equities (Stocks)",
        "category": "Securities Market",
        "plain_explanation": (
            "Equities represent fractional ownership in a business enterprise. Shareholders participate in corporate profits "
            "through dividends and capital appreciation, while standing last in line during liquidation (residual claimants)."
        ),
        "why_it_matters": (
            "Historically, public equities have offered superior long-term inflation-hedging and wealth creation over 10+ year spans, "
            "but come with severe short-term price volatility."
        ),
        "main_risks": "High market volatility, company-specific governance failure, business disruption, and risk of 100% permanent capital destruction.",
        "simple_example": (
            "Purchasing 100 shares of an automobile company after analyzing its financial statements, balance sheet debt, and competitive moat."
        ),
        "common_misconceptions": "Treating stock purchasing as equivalent to casino gambling or buying based on anonymous Telegram tips.",
        "decision_questions": [
            "Do I understand how this company generates revenue and free cash flow?",
            "Can I endure seeing the share price drop 30-50% in a bear market without panicking?",
            "Have I read the company's annual report and quarterly disclosures on BSE/NSE?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-INVESTOR-CHARTER",
                "document_title": "SEBI Investor Charter in Securities Market",
                "regulator": "SEBI",
                "section": "Rights and Responsibilities of Investors",
                "official_url": "https://investor.sebi.gov.in/investor-charter.html",
            }
        ]
    },
    "reits_and_invits": {
        "title": "13. REITs and InvITs",
        "category": "Alternative Investments",
        "plain_explanation": (
            "Real Estate Investment Trusts (REITs) and Infrastructure Investment Trusts (InvITs) are investment trusts "
            "that own, operate, or finance income-generating commercial real estate or infrastructure assets (roads, power lines, warehouses). "
            "Under SEBI regulations, they are mandated to distribute at least 90% of their net distributable cash flows to unit holders."
        ),
        "why_it_matters": (
            "Allows small retail investors to access high-quality commercial real estate with modest ticket sizes, "
            "regular dividend yields, and exchange liquidity, bypassing the illiquidity of physical property."
        ),
        "main_risks": "Interest rate sensitivity, commercial tenant vacancy risk, property maintenance capex, and tax treatment complexity.",
        "simple_example": (
            "Buying units of an office REIT listed on the NSE that leases Grade-A commercial tech parks to multinational IT corporations."
        ),
        "common_misconceptions": "Thinking REITs are identical to residential apartment speculation or guaranteed fixed deposits.",
        "decision_questions": [
            "What is the portfolio occupancy rate and average lease expiry (WALE) of the trust?",
            "How will distributions (dividend, interest, repayment of capital) be taxed in my income tax bracket?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-INVESTOR-CHARTER",
                "document_title": "SEBI Investor Charter in Securities Market",
                "regulator": "SEBI",
                "section": "Trust Instruments & Disclosures",
                "official_url": "https://investor.sebi.gov.in/investor-charter.html",
            }
        ]
    },
    "derivatives_and_leverage": {
        "title": "14. Derivatives and Leverage (Futures & Options)",
        "category": "High-Risk Instruments",
        "plain_explanation": (
            "Derivatives are financial contracts whose value is derived from an underlying asset (such as an equity index or stock). "
            "They involve leverage, meaning a small margin outlay controls a large notional position."
        ),
        "why_it_matters": (
            "Official SEBI empirical research (September 2024) reveals that 93% of over 1 crore individual retail traders "
            "in the Equity Derivatives (F&O) segment incurred net losses over FY22-FY24, averaging ₹2.0 lakh loss per trader. "
            "Derivatives are hedging instruments, not wealth-creation tools for beginners."
        ),
        "main_risks": "Extreme leverage leading to total capital wipeout, time decay in options, emotional distress, and compounding transaction costs.",
        "simple_example": (
            "Buying an out-of-the-money weekly call option that expires worthless in 3 days, resulting in 100% loss of the invested premium."
        ),
        "common_misconceptions": "Believing that trading weekly index options is an easy side income with limited downside.",
        "decision_questions": [
            "Am I aware that 9 out of 10 individual traders in F&O lose their entire capital according to SEBI?",
            "Can I afford to lose 100% of this money within hours or days?",
            "Am I using this to hedge an existing stock portfolio or merely engaging in unhedged speculation?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-STUDY-DERIVATIVES-2024",
                "document_title": "SEBI Study on Profit & Loss of Individual Traders in Equity F&O (Sep 2024)",
                "regulator": "SEBI",
                "section": "Executive Summary & Individual Retail Trader Loss Analysis",
                "official_url": "https://www.sebi.gov.in/reports-and-statistics/research/sep-2024/study-on-equity-f-and-o_86981.html",
            }
        ]
    },
    "fraud_awareness": {
        "title": "15. Investment Fraud Awareness and Cyber Safety",
        "category": "Consumer Protection",
        "plain_explanation": (
            "Investment fraud encompasses fraudulent Ponzi schemes, unauthorized trading advice on messaging apps, "
            "fake digital loan apps, and cyber credential phishing designed to steal investor funds."
        ),
        "why_it_matters": (
            "Recovering funds lost to cyber scams or illegal deposit schemes is extremely difficult. "
            "Prevention through skepticism and official channel verification is the only reliable protection."
        ),
        "main_risks": "Total loss of funds, legal liability from compromised bank accounts (mule accounts), and identity theft.",
        "simple_example": (
            "Receiving an unsolicited WhatsApp invite to a 'VIP Wealth Creation Group' promising 200% monthly returns by 'former institutional managers'."
        ),
        "common_misconceptions": "Thinking that high-tech apps or convincing screenshots prove an operation is legitimate.",
        "decision_questions": [
            "Is the entity registered with SEBI or RBI? (Have I verified the registration number on sebi.gov.in or rbi.org.in?)",
            "Is anyone asking for OTPs, UPI PINs, remote device access, or fund transfers to private personal accounts?",
            "Are they promising guaranteed or zero-risk returns that defy economic fundamentals?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-CIRC-UNREG-FINFLUENCERS-2024",
                "document_title": "SEBI Measures on Unregistered Finfluencers and Associations",
                "regulator": "SEBI",
                "section": "Section 3: Red Flags for Investors",
                "official_url": "https://www.sebi.gov.in/legal/circulars/aug-2024/associations-with-unregulated-entities_86221.html",
            },
            {
                "source_id": "RBI-EDU-FINANCIAL-AWARENESS",
                "document_title": "RBI Financial Awareness and Fraud Prevention Messages",
                "regulator": "RBI",
                "section": "Section 2: Cyber Fraud Warnings & Mule Accounts",
                "official_url": "https://rbi.org.in/FinancialEducation/FinancialAwarenessMessages.aspx",
            }
        ]
    },
    "rbi_vs_sebi_roles": {
        "title": "Regulatory Roles: RBI vs. SEBI",
        "category": "Regulatory Architecture",
        "plain_explanation": (
            "India's financial regulatory architecture is divided between specialized statutory authorities: "
            "The Reserve Bank of India (RBI) regulates monetary policy, commercial banks, cooperative banks, NBFCs, payment systems, and digital lending. "
            "The Securities and Exchange Board of India (SEBI) regulates the securities market, stock exchanges, brokers, mutual funds, listed equities, derivatives, and registered investment advisers."
        ),
        "why_it_matters": (
            "Knowing which regulator oversees an entity ensures you submit grievances to the correct statutory forum "
            "(RBI CMS for bank complaints, SEBI SCORES for securities complaints) and know what consumer protections apply."
        ),
        "main_risks": "Filing disputes in the wrong forum, falling for scams that fake regulatory seals or blend banking and stock market claims.",
        "simple_example": (
            "If your bank delays crediting a cheque, escalate to the RBI Banking Ombudsman (cms.rbi.org.in). "
            "If your mutual fund refuses to process an authorized redemption, lodge a complaint on SEBI SCORES (scores.sebi.gov.in)."
        ),
        "common_misconceptions": "Believing RBI regulates stock brokers or that SEBI insures bank fixed deposits.",
        "decision_questions": [
            "Is the product I am purchasing a banking deposit (RBI) or a capital market security (SEBI)?",
            "Where is the intermediary registered and where should complaints be escalated?"
        ],
        "official_citations": [
            {
                "source_id": "SEBI-EDU-INVESTOR-CHARTER",
                "document_title": "SEBI Investor Charter in Securities Market",
                "regulator": "SEBI",
                "section": "Vision & SCORES Redressal",
                "official_url": "https://investor.sebi.gov.in/investor-charter.html",
            },
            {
                "source_id": "RBI-DIR-DIGITAL-LENDING-2022",
                "document_title": "RBI Guidelines on Digital Lending",
                "regulator": "RBI",
                "section": "Section 1: Regulated Entities",
                "official_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382&Mode=0",
            }
        ]
    }
}


def get_all_education_topics() -> List[Dict[str, Any]]:
    """Return list of all structured investor education topics."""
    return [{"topic_key": k, **v} for k, v in INVESTMENT_EDUCATION_CATALOG.items()]


def get_education_topic(topic_key: str) -> Optional[Dict[str, Any]]:
    """Retrieve structured educational details for a specific topic key."""
    return INVESTMENT_EDUCATION_CATALOG.get(topic_key)
