from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    user_input: str
    is_valid: bool
    result: str


def validate_input(state: WorkflowState) -> dict:
    is_valid = bool(state["user_input"].strip())

    return {"is_valid": is_valid}


def route_input(state: WorkflowState) -> Literal["process", "reject"]:
    if state["is_valid"]:
        return "process"

    return "reject"


def process_input(state: WorkflowState) -> dict:
    return {"result": state["user_input"].strip().upper()}


def reject_input(state: WorkflowState) -> dict:
    return {"result": "Error: Input cannot be empty."}


builder = StateGraph(WorkflowState)

builder.add_node("validate_input", validate_input)
builder.add_node("process_input", process_input)
builder.add_node("reject_input", reject_input)

builder.add_edge(START, "validate_input")

builder.add_conditional_edges(
    "validate_input",
    route_input,
    {
        "process": "process_input",
        "reject": "reject_input",
    },
)

builder.add_edge("process_input", END)
builder.add_edge("reject_input", END)

graph = builder.compile()


if __name__ == "__main__":
    test_inputs = ["CareerAlign AI", "   "]

    for user_input in test_inputs:
        result = graph.invoke(
            {
                "user_input": user_input,
                "is_valid": False,
                "result": "",
            }
        )

        print(f"Input: {user_input!r}")
        print(f"Result: {result['result']}")
        print("-" * 40)
