import operator
import typing as t
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command as LangGraphCommand
from langgraph.types import interrupt

from unfazed_checkpointer.services import TortoiseCheckpointSaver

# ==================== State & Nodes ====================


class SimpleState(t.TypedDict):
    foo: str
    bar: t.Annotated[list[str], operator.add]


def simple_node_a(state: SimpleState) -> dict[str, t.Any]:
    return {"foo": "a", "bar": ["a"]}


def simple_node_b(state: SimpleState) -> dict[str, t.Any]:
    return {"foo": "b", "bar": ["b"]}


class InterruptState(t.TypedDict):
    foo: str
    bar: t.Annotated[list[str], operator.add]


def interrupt_node_b(state: InterruptState) -> dict[str, t.Any]:
    """Runs first, sets initial foo value."""
    return {"foo": "b", "bar": ["b"]}


def interrupt_node_a(state: InterruptState) -> dict[str, t.Any]:
    """Runs second, interrupts and modifies foo on resume."""
    approved = interrupt("Do you want to proceed?")
    return {"foo": f"a-approved:{approved}", "bar": ["a"]}


# ==================== Integration Tests ====================


class TestSimpleGraphExecution:
    """Test basic graph execution with TortoiseCheckpointSaver."""

    async def test_simple_graph_runs_to_completion(self) -> None:
        """A simple two-node graph should run to completion and store checkpoints."""
        workflow = StateGraph(SimpleState)
        workflow.add_node("node_a", simple_node_a)
        workflow.add_node("node_b", simple_node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        result = await graph.ainvoke(
            t.cast(SimpleState, {"foo": "init", "bar": ["init"]}), config
        )

        assert result["foo"] == "b"
        assert "init" in result["bar"]
        assert "a" in result["bar"]
        assert "b" in result["bar"]

    async def test_checkpoints_persisted_after_execution(self) -> None:
        """After graph execution, checkpoints should be retrievable via alist."""
        workflow = StateGraph(SimpleState)
        workflow.add_node("node_a", simple_node_a)
        workflow.add_node("node_b", simple_node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        await graph.ainvoke(
            t.cast(SimpleState, {"foo": "init", "bar": ["init"]}), config
        )

        checkpoints = [cp async for cp in checkpointer.alist(config)]
        assert len(checkpoints) > 0

    async def test_get_latest_state_after_execution(self) -> None:
        """aget_tuple should return the latest state after execution."""
        workflow = StateGraph(SimpleState)
        workflow.add_node("node_a", simple_node_a)
        workflow.add_node("node_b", simple_node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        await graph.ainvoke(
            t.cast(SimpleState, {"foo": "init", "bar": ["init"]}), config
        )

        state = await graph.aget_state(config)
        assert state is not None
        assert state.values["foo"] == "b"


class TestInterruptAndResume:
    """Test interrupt/resume workflow: START -> node_b -> node_a(interrupt) -> END."""

    async def test_interrupt_pauses_after_node_b(self) -> None:
        """node_b runs first and sets foo='b', then node_a hits interrupt and pauses."""
        workflow = StateGraph(InterruptState)
        workflow.add_node("node_b", interrupt_node_b)
        workflow.add_node("node_a", interrupt_node_a)
        workflow.add_edge(START, "node_b")
        workflow.add_edge("node_b", "node_a")
        workflow.add_edge("node_a", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        result = await graph.ainvoke(
            t.cast(InterruptState, {"foo": "init", "bar": ["init"]}), config
        )

        # node_b completed, but node_a paused at interrupt — foo stays at node_b's value
        assert result["foo"] == "b"
        assert result["bar"] == ["init", "b"]

        # State should show pending interrupt on node_a
        state = await graph.aget_state(config)
        assert state is not None
        assert len(state.tasks) > 0
        assert any(
            hasattr(task, "interrupts") and task.interrupts for task in state.tasks
        )

    async def test_resume_completes_execution(self) -> None:
        """Resuming after interrupt should let node_a finish and override foo."""
        workflow = StateGraph(InterruptState)
        workflow.add_node("node_b", interrupt_node_b)
        workflow.add_node("node_a", interrupt_node_a)
        workflow.add_edge(START, "node_b")
        workflow.add_edge("node_b", "node_a")
        workflow.add_edge("node_a", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        # First invoke — node_b sets foo="b", then node_a hits interrupt
        result = await graph.ainvoke(
            t.cast(InterruptState, {"foo": "init", "bar": ["init"]}), config
        )
        assert result["foo"] == "b"

        # Resume — node_a completes and overrides foo
        result = await graph.ainvoke(LangGraphCommand(resume=True), config)

        assert result["foo"] == "a-approved:True"
        assert "init" in result["bar"]
        assert "b" in result["bar"]
        assert "a" in result["bar"]

    async def test_resume_value_passed_to_node(self) -> None:
        """The resume value should be received by interrupt() in node_a."""
        workflow = StateGraph(InterruptState)
        workflow.add_node("node_b", interrupt_node_b)
        workflow.add_node("node_a", interrupt_node_a)
        workflow.add_edge(START, "node_b")
        workflow.add_edge("node_b", "node_a")
        workflow.add_edge("node_a", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        # First invoke — hits interrupt in node_a
        await graph.ainvoke(
            t.cast(InterruptState, {"foo": "init", "bar": ["init"]}), config
        )

        # Resume with a custom value
        result = await graph.ainvoke(LangGraphCommand(resume="yes"), config)

        # node_a received "yes" from interrupt, foo changes from "b" to "a-approved:yes"
        assert result["foo"] == "a-approved:yes"

    async def test_checkpoints_after_full_interrupt_resume_cycle(self) -> None:
        """After interrupt and resume, multiple checkpoints should exist."""
        workflow = StateGraph(InterruptState)
        workflow.add_node("node_b", interrupt_node_b)
        workflow.add_node("node_a", interrupt_node_a)
        workflow.add_edge(START, "node_b")
        workflow.add_edge("node_b", "node_a")
        workflow.add_edge("node_a", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        # Invoke -> node_b completes -> node_a interrupts -> resume -> node_a completes
        await graph.ainvoke(
            t.cast(InterruptState, {"foo": "init", "bar": ["init"]}), config
        )
        await graph.ainvoke(LangGraphCommand(resume=True), config)

        checkpoints = [cp async for cp in checkpointer.alist(config)]
        # Should have multiple checkpoints (at least: start, after node_b, interrupt, resume)
        assert len(checkpoints) >= 3

    async def test_delete_thread_cleans_up_after_execution(self) -> None:
        """Deleting a thread should remove all data created during graph execution."""
        workflow = StateGraph(SimpleState)
        workflow.add_node("node_a", simple_node_a)
        workflow.add_node("node_b", simple_node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)

        checkpointer = TortoiseCheckpointSaver()
        graph = workflow.compile(checkpointer=checkpointer)

        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        await graph.ainvoke(
            t.cast(SimpleState, {"foo": "init", "bar": ["init"]}), config
        )

        # Verify data exists
        checkpoints_before = [cp async for cp in checkpointer.alist(config)]
        assert len(checkpoints_before) > 0

        # Delete thread
        await checkpointer.adelete_thread(thread_id)

        # Verify all cleaned up
        checkpoints_after = [cp async for cp in checkpointer.alist(config)]
        assert len(checkpoints_after) == 0
