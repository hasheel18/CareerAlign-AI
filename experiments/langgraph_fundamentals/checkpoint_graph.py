from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    user_input: str
    result: str


def process_input(state: WorkflowState) -> dict:
    print("Processing input...")

    return {
        "result": state["user_input"].upper()
    }


builder = StateGraph(WorkflowState)

builder.add_node("process_input", process_input)

builder.add_edge(START, "process_input")
builder.add_edge("process_input", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "careeralign-session-1"
        }
    }

    result = graph.invoke(
        {
            "user_input": "CareerAlign AI",
            "result": "",
        },
        config=config,
    )

    print("\nFinal result:", result["result"])

    checkpoint = graph.get_state(config)

    print("\nSaved checkpoint:")
    print(checkpoint.values)