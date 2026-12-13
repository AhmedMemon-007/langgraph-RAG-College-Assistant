from create_database import database
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pathlib import Path
from judge import judgeLLM

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    task="text-generation",
    temperature=0.3,
    max_new_tokens=1024
)
llm = ChatHuggingFace(llm=model)

academic_retriever = database(str(BASE_DIR / "academics_handbook.pdf"))
fee_retriever = database(str(BASE_DIR / "fee_structure.pdf"))


class State(TypedDict):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


def classifier_node(state: State):
    """Decides if the query is 'academic', 'fee' or 'general'."""
    prompt = (
        "Classify this student message into ONE word: academic, fee, or general.\n"
        "- academic: courses, exams, attendance, rules, grades\n"
        "- fee: fees, payments, charges, scholarships\n"
        "- general: anything else (greetings, small talk)\n"
        "Return ONLY the one word.\n\n"
        f"Message: {state['messages'][-1].content}"
    )
    result = llm.invoke(prompt).content.strip().lower()

    if "academic" in result:
        category = "academic"
    elif "fee" in result:
        category = "fee"
    else:
        category = "general"
    return {"query_type": category}


def academic_node(state: State):
    """Gets chunks from the academic handbook."""
    query = state["messages"][-1].content
    docs = academic_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"retrieved_context": context}


def fee_node(state: State):
    """Gets chunks from the fee structure."""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"retrieved_context": context}


def general_node(state: State):
    """No retrieval needed."""
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


def response_node(state: State):
    """Writes the final answer."""
    programme = state["programme"]
    query = state["messages"][-1].content
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {programme} student. "
            f"Reply briefly and helpfully:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student. "
            f"Use the following context from the official college documents to answer "
            f"the question accurately. If the context mentions figures for different "
            f"programmes, highlight the one for {programme}.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
            f"Use ONLY the context. If something is not in the context, say you don't have that information."
        )

    history = state["messages"][:-1]
    if history:
        conversation = "\n".join(
            f"{message.type}: {message.content}" for message in history
        )
        prompt = (
            f"Conversation so far:\n{conversation}\n\n"
            "Use this history only to understand references in the current question. "
            "Prioritize the provided official document context.\n\n"
            f"{prompt}"
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}


def route_query(state: State):
    if state["query_type"] == "academic":
        return "academic"
    elif state["query_type"] == "fee":
        return "fee"
    else:
        return "general"


graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic", academic_node)
graph.add_node("fee", fee_node)
graph.add_node("general", general_node)
graph.add_node("response", response_node)

graph.add_edge(START, "classifier")
graph.add_conditional_edges("classifier", route_query)
graph.add_edge("academic", "response")
graph.add_edge("fee", "response")
graph.add_edge("general", "response")
graph.add_edge("response", END)

app = graph.compile()


def main():
    programmes = {1: "BCA", 2: "BBA", 3: "B.Com (H)"}
    print("Choose your programme:\n1. BCA\n2. BBA\n3. B.Com (H)")
    try:
        choice = int(input("Enter 1, 2 or 3: "))
    except ValueError:
        choice = 1
    programme = programmes.get(choice, "BCA")
    print(f"\nGreat! You're set as a {programme} student.")
    print("Type 'exit' or 'quit' to leave.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ("exit", "quit"):
            break
        choice = input("Do you want the answers to be judged by AI too? (yes/no): ")
        while choice.lower() not in ("yes", "no"):
            choice = input("Please type yes or no: ")
        if choice.lower() == "yes":
            result = app.invoke({
                "programme": programme,
                "messages": [("human", user_input)]
            })
            answer = result["messages"][-1].content
            context = result["retrieved_context"]
            print(f"\nBot: {result['messages'][-1].content}\n")
            print("Judge: ",judgeLLM(llm,context,answer))
        else:
            user_input = input("You: ")
            if user_input.lower() in ("exit", "quit"):
                break

            result = app.invoke({
                "programme": programme,
                "messages": [("human", user_input)]
            })
            print(result["messages"][-1].content)



if __name__ == "__main__":
    main()