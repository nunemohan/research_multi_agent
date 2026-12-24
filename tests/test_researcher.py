
from rag.retriever import retrieve_documents
from agents.researcher import research_agent


def test_researcher_agent():

    question = (
        "What are the major security risks "
        "of enterprise GenAI?"
    )

    # Retrieve documents from FAISS
    documents = retrieve_documents(
        question,
        k=3
    )

    # Prepare shared state
    state = {
        "question": question,
        "documents": documents
    }

    # Execute Researcher Agent
    result = research_agent(state)

    findings = result["research_findings"]

    # Validate output
    assert findings["question"]
    assert findings["summary"]
    assert len(findings["findings"]) > 0

    for finding in findings["findings"]:

        assert finding["claim"]
        assert finding["explanation"]
        assert len(finding["evidence"]) > 0

        for evidence in finding["evidence"]:

            assert evidence["source"]
            assert evidence["chunk_id"] is not None
            assert evidence["evidence_quote"]

    print("\nResearcher Agent test passed!")

    print("\nResearch Summary:")
    print(findings["summary"])

    print("\nResearch Findings:")

    for finding in findings["findings"]:

        print("\nFinding:", finding["claim"])

        for evidence in finding["evidence"]:

            print("Source:", evidence["source"])
            print("Chunk:", evidence["chunk_id"])
            print("Evidence:", evidence["evidence_quote"])


if __name__ == "__main__":
    test_researcher_agent()
