def judgeLLM(llm, context, answer):
    if context == "NO_RETRIEVAL_NEEDED":
        return "NOT JUDGED"
    prompt = (
        "Check the ANSWER against the CONTEXT.\n"
        "For each fact in the ANSWER that is NOT in the CONTEXT, write one line like this:\n"
        "Not supported because \"<fact>\" is not written in the context.\n"
        "If every fact is in the CONTEXT, reply with only: ALL SUPPORTED\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    return llm.invoke(prompt).content.strip()