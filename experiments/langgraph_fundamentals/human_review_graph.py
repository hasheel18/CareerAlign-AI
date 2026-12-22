from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class WorkflowState(TypedDict):
    cv_draft: str
    approval_status: str
    final_result: str


def prepare_cv(state: WorkflowState) -> dict:
    print("Preparing adapted CV...")

    return {
        "cv_draft": "Adapted CV: Python, LangGraph, and RAG experience."
    }


def human_review(state: WorkflowState) -> dict:
    print("\nWaiting for human review...")

    decision = interrupt(
        {
            "message": "Please review the adapted CV.",
            "cv_draft": state["cv_draft"],
        }
    )

    return {"approval_status": decision}


def finalize_cv(state: WorkflowState) -> dict:
    if state["approval_status"] == "approved":
        return {"final_result": "CV approved and finalized."}

    return {"final_result": "CV rejected. Finalization stopped."}


builder = StateGraph(WorkflowState)

builder.add_node("prepare_cv", prepare_cv)
builder.add_node("human_review", human_review)
builder.add_node("finalize_cv", finalize_cv)

builder.add_edge(START, "prepare_cv")
builder.add_edge("prepare_cv", "human_review")
builder.add_edge("human_review", "finalize_cv")
builder.add_edge("finalize_cv", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "careeralign-human-review-1"
        }
    }

    # Start the workflow.
    graph.invoke(
        {
            "cv_draft": "",
            "approval_status": "",
            "final_result": "",
        },
        config=config,
    )

    # Inspect the interrupted workflow.
    snapshot = graph.get_state(config)

    print("\nWorkflow paused.")
    print("Current state:", snapshot.values)
    print("Next node:", snapshot.next)

    # Simulate a human approving the CV.
    print("\nHuman decision: APPROVED")

    result = graph.invoke(
        Command(resume="approved"),
        config=config,
    )

    print("\nFinal result:", result["final_result"])