"""Indian Budget and Policy Intelligence using official source links."""

from datetime import datetime, timezone

POLICY_SOURCES = [
    {
        "name": "Union Budget of India",
        "authority": "Ministry of Finance",
        "description": (
            "Official Union Budget documents, budget speeches, "
            "receipts, expenditure and fiscal policy information."
        ),
        "url": "https://www.indiabudget.gov.in/",
        "category": "Union Budget",
    },
    {
        "name": "Economic Survey of India",
        "authority": "Ministry of Finance",
        "description": (
            "Official economic survey documents and analysis of "
            "India's economic performance and outlook."
        ),
        "url": "https://www.indiabudget.gov.in/economicsurvey/",
        "category": "Economic Outlook",
    },
    {
        "name": "Reserve Bank of India",
        "authority": "RBI",
        "description": (
            "Monetary policy statements, policy rates, inflation "
            "commentary and official monetary policy publications."
        ),
        "url": "https://www.rbi.org.in/",
        "category": "Monetary Policy",
    },
    {
        "name": "SEBI Circulars",
        "authority": "SEBI",
        "description": (
            "Official securities-market circulars, regulatory "
            "announcements and investor-protection measures."
        ),
        "url": "https://www.sebi.gov.in/legal/circulars.html",
        "category": "Market Regulation",
    },
    {
        "name": "Ministry of Statistics and Programme Implementation",
        "authority": "MoSPI",
        "description": (
            "Official national statistical releases, including "
            "economic and price-index publications."
        ),
        "url": "https://www.mospi.gov.in/",
        "category": "Economic Indicators",
    },
]


def get_policy_sources():
    """Return official policy source records with provenance metadata."""
    checked_at = datetime.now(timezone.utc).isoformat()

    return [
        {
            **source,
            "source_type": "Official portal",
            "retrieved_at": None,
            "last_checked_at": checked_at,
            "verification_status": "Official source portal identified",
            "content_status": (
                "Portal link provided; individual documents and their "
                "latest publication dates have not been fetched or verified."
            ),
        }
        for source in POLICY_SOURCES
    ]


def classify_policy_topic(topic: str) -> str:
    """Classify a user-selected topic for navigation, not factual inference."""
    value = topic.strip().lower()

    if any(word in value for word in ("budget", "fiscal", "expenditure", "tax")):
        return "Union Budget"
    if any(word in value for word in ("rbi", "repo", "inflation", "monetary")):
        return "Monetary Policy"
    if any(word in value for word in ("sebi", "circular", "investor", "securities")):
        return "Market Regulation"
    if any(word in value for word in ("gdp", "statistics", "economic survey", "growth")):
        return "Economic Indicators"

    return "All Policy Sources"
