
from langchain_openai import ChatOpenAI

from config.settings import settings
from agents.schemas import ResearchReport


# Initialize LLM
llm = ChatOpenAI(
    model=settings.CHAT_MODEL,
    temperature=0,
    api_key=settings.OPENAI_API_KEY
)

# Enforce structured output
research_llm = llm.with_structured_output(
    ResearchReport
)


def research_agent(state: dict) -> dict:
    """
    Researcher Agent:
    Analyzes retrieved documents and extracts
    evidence-backed research findings.
    """

    question = state["question"]
    documents = state["documents"]

    if not documents:
        return {
            "research_findings": {
                "question": question,
                "findings": [],
                "research_gaps": [
                    "No relevant documents were retrieved."
                ],
                "summary": "Research could not be completed."
            }
        }

    # Prepare retrieved context
    context_parts = []

    for doc in documents:

        context_parts.append(
            f"""
            Source: {doc['source']}
            Chunk ID: {doc['chunk_id']}

            Content:
            {doc['content']}
            """
        )

    context = "\n\n".join(context_parts)

    # Research prompt
    prompt = f"""
    You are an expert Researcher Agent.

    Your responsibility is to research the user's
    question using ONLY the provided documents.

    USER QUESTION:
    {question}

    RETRIEVED DOCUMENTS:
    {context}

    INSTRUCTIONS:

    1. Identify relevant information.
    2. Extract important research findings.
    3. Explain each finding using document evidence.
    4. Provide the exact source filename.
    5. Provide the exact chunk ID.
    6. Include an exact quotation copied from
       the supporting document.
    7. Never invent evidence or source references.
    8. If information is unavailable, mention it
       under research_gaps.
    9. Do not use external knowledge.
    10. Do not make unsupported assumptions.

    Return a structured ResearchReport.
    """

    # Generate structured research report
    report = research_llm.invoke(prompt)

    # Validate source references and quotations
    document_lookup = {
        (doc["source"], doc["chunk_id"]): doc["content"]
        for doc in documents
    }

    validated_findings = []

    for finding in report.findings:

        valid_evidence = []

        for evidence in finding.evidence:

            key = (
                evidence.source,
                evidence.chunk_id
            )

            original_content = document_lookup.get(key)

            if not original_content:
                continue

            # Verify quotation against original chunk
            normalized_original = " ".join(
                original_content.split()
            )

            normalized_quote = " ".join(
                evidence.evidence_quote.split()
            )

            if (
                normalized_quote
                and normalized_quote in normalized_original
            ):
                valid_evidence.append(
                    evidence.model_dump()
                )

        # Accept only findings with verified evidence
        if valid_evidence:

            validated_findings.append({
                "claim": finding.claim,
                "explanation": finding.explanation,
                "evidence": valid_evidence
            })

    research_result = {
        "question": report.question,
        "findings": validated_findings,
        "research_gaps": report.research_gaps,
        "summary": report.summary
    }

    print("\n[RESEARCHER AGENT]")
    print(f"Research findings: {len(validated_findings)}")
    print(f"Research gaps: {len(report.research_gaps)}")

    return {
        "research_findings": research_result
    }
