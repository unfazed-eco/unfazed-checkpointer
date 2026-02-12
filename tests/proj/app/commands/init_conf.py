import operator
import typing as t
import uuid

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command as LangGraphCommand
from langgraph.types import interrupt
from unfazed.command import BaseCommand

from unfazed_checkpointer.services import TortoiseCheckpointSaver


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


def interrupt_node_a(state: InterruptState) -> dict[str, t.Any]:
    """Runs first, sets initial foo value."""
    return {"foo": "b", "bar": ["b"]}


def interrupt_node_b(state: InterruptState) -> dict[str, t.Any]:
    """Runs second, interrupts and modifies foo on resume."""
    approved = interrupt("Do you want to proceed?")
    return {"foo": f"a-approved:{approved}", "bar": ["a"]}


class Command(BaseCommand):
    @t.override
    async def handle(self, **options: dict[str, t.Any]) -> None:
        workflow = StateGraph(SimpleState)
        workflow.add_node("node_a", simple_node_a)
        workflow.add_node("node_b", simple_node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)

        thread_id = str(uuid.uuid4())
        saver = TortoiseCheckpointSaver()

        graph = workflow.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}
        await graph.ainvoke(SimpleState(foo="init", bar=["init"]), config)

        # resume the graph
        await graph.ainvoke(LangGraphCommand(resume=True), config)

        return "ok"
