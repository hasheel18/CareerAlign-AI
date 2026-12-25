
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy


class WorkflowState(TypedDict):
    attempts: int
    result: str


def build_graph():
    # Simulates an external service that eventually recovers.
    service = {"attempts": 0}

    def unreliable_task(state: WorkflowState) -> dict:
        service["attempts"] += 1
        current_attempt = service["attempts"]

        print(f"Attempt {current_attempt}")

        if current_attempt < 3:
            raise ConnectionError("Temporary service unavailable")

        return {
            "attempts": current_attempt,
            "result": "Task completed successfully",
        }

    builder = StateGraph(WorkflowState)

    builder.add_node(
        "unreliable_task",
        unreliable_task,
        retry_policy=RetryPolicy(
            max_attempts=3,
            retry_on=(ConnectionError,),
        ),
    )

    builder.add_edge(START, "unreliable_task")
    builder.add_edge("unreliable_task", END)

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()

    result = graph.invoke(
        {
            "attempts": 0,
            "result": "",
        }
    )

    print("\nFinal result:", result["result"])
    print("Total attempts:", result["attempts"])