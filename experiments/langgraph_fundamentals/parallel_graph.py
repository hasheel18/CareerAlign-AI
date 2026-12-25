
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    results: Annotated[list[str], operator.add]
    summary: str


def research_employer(state: WorkflowState) -> dict:
    print("Research Agent: Researching employer...")
    return {"results": ["Employer research completed"]}


def analyze_cv(state: WorkflowState) -> dict:
    print("CV Analysis Agent: Analyzing candidate CV...")
    return {"results": ["CV analysis completed"]}


def combine_results(state: WorkflowState) -> dict:
    print("Combining results...")

    summary = " | ".join(sorted(state["results"]))

    return {"summary": summary}


builder = StateGraph(WorkflowState)

builder.add_node("research_employer", research_employer)
builder.add_node("analyze_cv", analyze_cv)
builder.add_node("combine_results", combine_results)

# Start both independent tasks in parallel.
builder.add_edge(START, "research_employer")
builder.add_edge(START, "analyze_cv")

# Wait for both tasks before combining their results.
builder.add_edge("research_employer", "combine_results")
builder.add_edge("analyze_cv", "combine_results")

builder.add_edge("combine_results", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "results": [],
            "summary": "",
        }
    )

    print("\nFinal results:")
    for item in result["results"]:
        print("-", item)

    print("\nSummary:", result["summary"])