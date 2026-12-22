import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    messages: Annotated[list[str], operator.add]


def receive_input(state: WorkflowState) -> dict:
    return {"messages": ["Input received"]}


def validate_input(state: WorkflowState) -> dict:
    return {"messages": ["Input validated"]}


def process_input(state: WorkflowState) -> dict:
    return {"messages": ["Input processed"]}


builder = StateGraph(WorkflowState)

builder.add_node("receive_input", receive_input)
builder.add_node("validate_input", validate_input)
builder.add_node("process_input", process_input)

builder.add_edge(START, "receive_input")
builder.add_edge("receive_input", "validate_input")
builder.add_edge("validate_input", "process_input")
builder.add_edge("process_input", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke({"messages": []})

    print("Workflow messages:")
    for message in result["messages"]:
        print("-", message)