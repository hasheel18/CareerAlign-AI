from typing import TypedDict

from langgraph.graph import END, START, StateGraph


# 1. Define the shared workflow state
class WorkflowState(TypedDict):
    user_input: str
    result: str


# 2. Define the first node
def validate_input(state: WorkflowState) -> dict:
    user_input = state["user_input"].strip()

    if not user_input:
        raise ValueError("Input cannot be empty.")

    return {"user_input": user_input}


# 3. Define the second node
def process_input(state: WorkflowState) -> dict:
    return {"result": state["user_input"].upper()}


# 4. Build the graph
builder = StateGraph(WorkflowState)

builder.add_node("validate_input", validate_input)
builder.add_node("process_input", process_input)

builder.add_edge(START, "validate_input")
builder.add_edge("validate_input", "process_input")
builder.add_edge("process_input", END)


# 5. Compile the graph
graph = builder.compile()


# 6. Execute the graph
if __name__ == "__main__":
    initial_state = {"user_input": "CareerAlign AI"}

    final_state = graph.invoke(initial_state)

    print("Initial input:", initial_state["user_input"])
    print("Final result:", final_state["result"])
