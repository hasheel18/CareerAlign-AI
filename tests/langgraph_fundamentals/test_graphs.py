
import pytest

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)
from langgraph.types import Command

from experiments.langgraph_fundamentals.basic_graph import (
    graph as basic_graph,
)
from experiments.langgraph_fundamentals.conditional_graph import (
    graph as conditional_graph,
)
from experiments.langgraph_fundamentals.reducer_graph import (
    graph as reducer_graph,
)
from experiments.langgraph_fundamentals.parallel_graph import (
    graph as parallel_graph,
)
from experiments.langgraph_fundamentals.retry_graph import (
    build_graph as build_retry_graph,
)
from experiments.langgraph_fundamentals.human_review_graph import (
    graph as human_review_graph,
)
from experiments.langgraph_fundamentals.llm_streaming_graph import (
    build_graph as build_streaming_graph,
)
from experiments.langgraph_fundamentals.checkpoint_graph import (
    graph as checkpoint_graph,
)
from experiments.langgraph_fundamentals.streaming_graph import (
    graph as custom_streaming_graph,
)


# --------------------------------------------------
# Basic graph tests
# --------------------------------------------------

def test_basic_graph_processes_input():
    result = basic_graph.invoke(
        {
            "user_input": "CareerAlign AI",
            "result": "",
        }
    )

    assert result["result"] == "CAREERALIGN AI"


def test_basic_graph_rejects_empty_input():
    with pytest.raises(ValueError, match="Input cannot be empty"):
        basic_graph.invoke(
            {
                "user_input": "   ",
                "result": "",
            }
        )


# --------------------------------------------------
# Conditional graph tests
# --------------------------------------------------

def test_conditional_graph_processes_valid_input():
    result = conditional_graph.invoke(
        {
            "user_input": "CareerAlign AI",
            "is_valid": False,
            "result": "",
        }
    )

    assert result["result"] == "CAREERALIGN AI"


def test_conditional_graph_rejects_empty_input():
    result = conditional_graph.invoke(
        {
            "user_input": "   ",
            "is_valid": False,
            "result": "",
        }
    )

    assert result["result"] == "Error: Input cannot be empty."


# --------------------------------------------------
# Reducer graph tests
# --------------------------------------------------

def test_reducer_graph_accumulates_messages():
    result = reducer_graph.invoke({"messages": []})

    assert result["messages"] == [
        "Input received",
        "Input validated",
        "Input processed",
    ]


def test_reducer_preserves_existing_messages():
    result = reducer_graph.invoke(
        {"messages": ["Workflow started"]}
    )

    assert result["messages"] == [
        "Workflow started",
        "Input received",
        "Input validated",
        "Input processed",
    ]


# --------------------------------------------------
# Parallel graph tests
# --------------------------------------------------

def test_parallel_graph_combines_agent_results():
    result = parallel_graph.invoke(
        {
            "results": [],
            "summary": "",
        }
    )

    assert sorted(result["results"]) == [
        "CV analysis completed",
        "Employer research completed",
    ]


def test_parallel_graph_creates_combined_summary():
    result = parallel_graph.invoke(
        {
            "results": [],
            "summary": "",
        }
    )

    assert result["summary"] == (
        "CV analysis completed | Employer research completed"
    )


# --------------------------------------------------
# Retry graph tests
# --------------------------------------------------

def test_retry_graph_succeeds_after_temporary_failures():
    graph = build_retry_graph()

    result = graph.invoke(
        {
            "attempts": 0,
            "result": "",
        }
    )

    assert result["attempts"] == 3
    assert result["result"] == "Task completed successfully"


def test_retry_graph_fails_after_max_attempts():
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import RetryPolicy

    def always_failing_task(state):
        raise ConnectionError("Service unavailable")

    builder = StateGraph(dict)

    builder.add_node(
        "failing_task",
        always_failing_task,
        retry_policy=RetryPolicy(
            max_attempts=3,
            retry_on=(ConnectionError,),
        ),
    )

    builder.add_edge(START, "failing_task")
    builder.add_edge("failing_task", END)

    graph = builder.compile()

    with pytest.raises(ConnectionError, match="Service unavailable"):
        graph.invoke({})


# --------------------------------------------------
# Human review graph tests
# --------------------------------------------------

def test_human_review_graph_approves_cv():
    config = {
        "configurable": {
            "thread_id": "test-approval"
        }
    }

    human_review_graph.invoke(
        {
            "cv_draft": "",
            "approval_status": "",
            "final_result": "",
        },
        config=config,
    )

    result = human_review_graph.invoke(
        Command(resume="approved"),
        config=config,
    )

    assert result["approval_status"] == "approved"
    assert result["final_result"] == "CV approved and finalized."


def test_human_review_graph_rejects_cv():
    config = {
        "configurable": {
            "thread_id": "test-rejection"
        }
    }

    human_review_graph.invoke(
        {
            "cv_draft": "",
            "approval_status": "",
            "final_result": "",
        },
        config=config,
    )

    result = human_review_graph.invoke(
        Command(resume="rejected"),
        config=config,
    )

    assert result["approval_status"] == "rejected"
    assert result["final_result"] == "CV rejected. Finalization stopped."


def test_human_review_graph_preserves_state_when_interrupted():
    config = {
        "configurable": {
            "thread_id": "test-interruption"
        }
    }

    human_review_graph.invoke(
        {
            "cv_draft": "",
            "approval_status": "",
            "final_result": "",
        },
        config=config,
    )

    snapshot = human_review_graph.get_state(config)

    assert snapshot.values["cv_draft"] == (
        "Adapted CV: Python, LangGraph, and RAG experience."
    )
    assert snapshot.next == ("human_review",)


# --------------------------------------------------
# LLM streaming graph tests
# --------------------------------------------------

def test_llm_streaming_graph_generates_answer():
    model = FakeListChatModel(
        responses=["Evidence matters."]
    )

    graph = build_streaming_graph(model)

    result = graph.invoke(
        {
            "question": "Why does evidence matter?",
            "answer": "",
        }
    )

    assert result["answer"] == "Evidence matters."


def test_llm_streaming_graph_emits_progress_events():
    model = FakeListChatModel(
        responses=["Evidence matters."]
    )

    graph = build_streaming_graph(model)

    events = list(
        graph.stream(
            {
                "question": "Why does evidence matter?",
                "answer": "",
            },
            stream_mode="custom",
        )
    )

    assert events == [
        "Starting LLM generation...",
        "LLM generation completed.",
    ]


def test_llm_streaming_graph_emits_message_chunks():
    model = FakeListChatModel(
        responses=["Evidence matters."]
    )

    graph = build_streaming_graph(model)

    events = list(
        graph.stream(
            {
                "question": "Why does evidence matter?",
                "answer": "",
            },
            stream_mode="messages",
        )
    )

    message_chunks = [
        message.content
        for message, metadata in events
        if message.content
    ]

    assert "".join(message_chunks) == "Evidence matters."
    assert len(message_chunks) > 1


# --------------------------------------------------
# Checkpoint graph tests
# --------------------------------------------------

def test_checkpoint_graph_saves_workflow_state():
    config = {
        "configurable": {
            "thread_id": "test-checkpoint"
        }
    }

    result = checkpoint_graph.invoke(
        {
            "user_input": "CareerAlign AI",
            "result": "",
        },
        config=config,
    )

    snapshot = checkpoint_graph.get_state(config)

    assert result["result"] == "CAREERALIGN AI"
    assert snapshot.values["result"] == "CAREERALIGN AI"
    assert snapshot.next == ()


# --------------------------------------------------
# Custom streaming graph tests
# --------------------------------------------------

def test_custom_streaming_graph_emits_progress_events():
    events = list(
        custom_streaming_graph.stream(
            {
                "user_input": "CareerAlign AI",
                "research": "",
                "analysis": "",
            },
            stream_mode="custom",
        )
    )

    assert events == [
        "Starting employer research...",
        "Website content retrieved.",
        "Extracting company requirements...",
        "Starting CV analysis...",
        "CV analysis completed.",
    ]


def test_custom_streaming_graph_completes_workflow():
    result = custom_streaming_graph.invoke(
        {
            "user_input": "CareerAlign AI",
            "research": "",
            "analysis": "",
        }
    )

    assert result["research"] == (
        "Research completed for CareerAlign AI"
    )
    assert result["analysis"] == (
        "Analysis completed successfully"
    )
