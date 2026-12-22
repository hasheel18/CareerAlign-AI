
from typing import Protocol, TypedDict

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    question: str
    answer: str


class StreamingModel(Protocol):
    def stream(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ):
        ...


def build_graph(model: StreamingModel):
    def generate_answer(
        state: WorkflowState,
        config: RunnableConfig,
    ) -> dict:
        writer = get_stream_writer()

        writer("Starting LLM generation...")

        answer_parts = []

        for chunk in model.stream(
            state["question"],
            config=config,
        ):
            if chunk.content:
                answer_parts.append(chunk.content)

        writer("LLM generation completed.")

        return {"answer": "".join(answer_parts)}

    builder = StateGraph(WorkflowState)

    builder.add_node("generate_answer", generate_answer)
    builder.add_edge(START, "generate_answer")
    builder.add_edge("generate_answer", END)

    return builder.compile()


if __name__ == "__main__":
    load_dotenv()

    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
    )

    graph = build_graph(model)

    initial_state = {
        "question": (
            "In one short paragraph, explain why CareerAlign AI "
            "must verify generated CV claims against source evidence."
        ),
        "answer": "",
    }

    print("\nStarting CareerAlign AI workflow...\n")

    for mode, chunk in graph.stream(
        initial_state,
        stream_mode=["custom", "messages"],
    ):
        if mode == "custom":
            print(f"\n[PROGRESS] {chunk}")

        elif mode == "messages":
            message, metadata = chunk

            if message.content:
                print(message.content, end="", flush=True)

    print("\n\nWorkflow completed.")