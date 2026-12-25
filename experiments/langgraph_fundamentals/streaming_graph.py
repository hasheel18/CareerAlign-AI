from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    user_input: str
    research: str
    analysis: str


def research_node(state: WorkflowState) -> dict:
    writer = get_stream_writer()

    writer("Starting employer research...")
    writer("Website content retrieved.")
    writer("Extracting company requirements...")

    return {
        "research": f"Research completed for {state['user_input']}"
    }


def analysis_node(state: WorkflowState) -> dict:
    writer = get_stream_writer()

    writer("Starting CV analysis...")
    writer("CV analysis completed.")

    return {
        "analysis": "Analysis completed successfully"
    }


builder = StateGraph(WorkflowState)

builder.add_node("research", research_node)
builder.add_node("analysis", analysis_node)

builder.add_edge(START, "research")
builder.add_edge("research", "analysis")
builder.add_edge("analysis", END)

graph = builder.compile()


if __name__ == "__main__":
    initial_state = {
        "user_input": "CareerAlign AI",
        "research": "",
        "analysis": "",
    }

    print("Starting workflow...\n")

    for event in graph.stream(
        initial_state,
        stream_mode="custom",
    ):
        print("Progress:", event)

    print("\nWorkflow completed.")