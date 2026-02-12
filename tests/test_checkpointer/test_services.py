import json
import typing as t
import uuid

import pytest
from langgraph.checkpoint.base import WRITES_IDX_MAP, CheckpointMetadata

from unfazed_checkpointer.models import Checkpoint as CheckpointModel
from unfazed_checkpointer.models import CheckpointBlob, CheckpointWrite
from unfazed_checkpointer.services import TortoiseCheckpointSaver

# ==================== Helpers ====================


def _make_config(
    thread_id: str,
    checkpoint_ns: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, t.Any]:
    """Build a minimal RunnableConfig dict for tests."""
    cfg: dict[str, t.Any] = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
        }
    }
    if checkpoint_id is not None:
        cfg["configurable"]["checkpoint_id"] = checkpoint_id
    return cfg


def _make_checkpoint(
    checkpoint_id: str | None = None,
    channel_values: dict | None = None,
    channel_versions: dict | None = None,
) -> dict[str, t.Any]:
    """Build a minimal Checkpoint dict for tests."""
    return {
        "v": 4,
        "id": checkpoint_id or str(uuid.uuid4()),
        "ts": "2025-01-01T00:00:00+00:00",
        "channel_values": channel_values or {},
        "channel_versions": channel_versions or {},
        "versions_seen": {},
        "pending_sends": [],
    }


def _make_metadata(
    source: str = "input",
    step: int = 0,
) -> CheckpointMetadata:
    """Build a minimal CheckpointMetadata."""
    return CheckpointMetadata(source=source, step=step, writes=None, parents={})


# ==================== get_next_version ====================


class TestGetNextVersion:
    async def test_from_none(self) -> None:
        """Starting from None should produce version 1."""
        saver = TortoiseCheckpointSaver()
        version = saver.get_next_version(None, None)
        assert isinstance(version, str)
        assert "." in version
        assert int(version.split(".")[0]) == 1

    async def test_from_string(self) -> None:
        """Passing a version string should increment the major part."""
        saver = TortoiseCheckpointSaver()
        first = saver.get_next_version(None, None)
        second = saver.get_next_version(first, None)
        assert int(second.split(".")[0]) == 2

    async def test_from_integer(self) -> None:
        """Passing an integer should increment it directly."""
        saver = TortoiseCheckpointSaver()
        version = saver.get_next_version(5, None)
        assert int(version.split(".")[0]) == 6

    async def test_increments_sequentially(self) -> None:
        """Version should keep incrementing across multiple calls."""
        saver = TortoiseCheckpointSaver()
        v = saver.get_next_version(None, None)
        for i in range(2, 6):
            v = saver.get_next_version(v, None)
            assert int(v.split(".")[0]) == i

    async def test_contains_random_component(self) -> None:
        """Each version should have a random component after the dot."""
        saver = TortoiseCheckpointSaver()
        v1 = saver.get_next_version(None, None)
        v2 = saver.get_next_version(None, None)
        # Same major version but random part should (almost certainly) differ
        assert v1.split(".")[0] == v2.split(".")[0]
        # Extremely unlikely to be equal
        assert v1 != v2


# ==================== Serialization Helpers ====================


class TestSerialization:
    async def test_load_metadata_from_dict(self) -> None:
        saver = TortoiseCheckpointSaver()
        meta = saver._load_metadata(
            {"source": "input", "step": 1, "writes": None, "parents": {}}
        )
        assert meta["source"] == "input"
        assert meta["step"] == 1

    async def test_load_metadata_from_string(self) -> None:
        saver = TortoiseCheckpointSaver()
        meta_str = json.dumps(
            {"source": "loop", "step": 2, "writes": {}, "parents": {}}
        )
        meta = saver._load_metadata(meta_str)
        assert meta["source"] == "loop"
        assert meta["step"] == 2

    async def test_dump_metadata(self) -> None:
        saver = TortoiseCheckpointSaver()
        meta = _make_metadata(source="input", step=0)
        result = saver._dump_metadata(meta)
        parsed = json.loads(result)
        assert parsed["source"] == "input"
        assert parsed["step"] == 0

    async def test_dump_and_load_metadata_roundtrip(self) -> None:
        saver = TortoiseCheckpointSaver()
        original = _make_metadata(source="loop", step=3)
        dumped = saver._dump_metadata(original)
        loaded = saver._load_metadata(dumped)
        assert loaded["source"] == original["source"]
        assert loaded["step"] == original["step"]

    async def test_load_blobs_empty(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._load_blobs([])
        assert result == {}

    async def test_load_blobs_skips_empty_type(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._load_blobs([("channel1", "empty", None)])
        assert result == {}

    async def test_load_blobs_skips_none_value(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._load_blobs([("channel1", "json", None)])
        assert result == {}

    async def test_dump_blobs_empty_versions(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._dump_blobs("thread-1", "", {}, {})
        assert result == []

    async def test_dump_blobs_with_values(self) -> None:
        saver = TortoiseCheckpointSaver()
        values = {"messages": [{"role": "user", "content": "hello"}]}
        versions = {"messages": "1.0"}
        result = saver._dump_blobs("thread-1", "ns", values, versions)
        assert len(result) == 1
        assert result[0]["thread_id"] == "thread-1"
        assert result[0]["channel"] == "messages"
        assert result[0]["version"] == "1.0"
        assert result[0]["type"] != "empty"
        assert result[0]["blob"] is not None

    async def test_dump_blobs_missing_value_uses_empty(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._dump_blobs("thread-1", "", {}, {"messages": "1.0"})
        assert len(result) == 1
        assert result[0]["type"] == "empty"
        assert result[0]["blob"] is None

    async def test_load_writes_empty(self) -> None:
        saver = TortoiseCheckpointSaver()
        result = saver._load_writes([])
        assert result == []

    async def test_dump_writes(self) -> None:
        saver = TortoiseCheckpointSaver()
        writes: list[tuple[str, t.Any]] = [("messages", "hello world")]
        result = saver._dump_writes("thread-1", "", "cp-1", "task-1", "", writes)
        assert len(result) == 1
        assert result[0]["thread_id"] == "thread-1"
        assert result[0]["checkpoint_id"] == "cp-1"
        assert result[0]["task_id"] == "task-1"
        assert result[0]["channel"] == "messages"
        assert result[0]["blob"] is not None

    async def test_dump_writes_multiple(self) -> None:
        saver = TortoiseCheckpointSaver()
        writes: list[tuple[str, t.Any]] = [
            ("messages", "hello"),
            ("output", "world"),
        ]
        result = saver._dump_writes("thread-1", "", "cp-1", "task-1", "", writes)
        assert len(result) == 2
        channels = {r["channel"] for r in result}
        assert channels == {"messages", "output"}


# ==================== Sync Interface ====================


class TestSyncRaises:
    async def test_list_raises(self) -> None:
        saver = TortoiseCheckpointSaver()
        with pytest.raises(NotImplementedError):
            list(saver.list(None))

    async def test_get_tuple_raises(self) -> None:
        saver = TortoiseCheckpointSaver()
        with pytest.raises(NotImplementedError):
            saver.get_tuple({"configurable": {"thread_id": "t1"}})

    async def test_put_raises(self) -> None:
        saver = TortoiseCheckpointSaver()
        with pytest.raises(NotImplementedError):
            saver.put({}, {}, {}, {})  # type: ignore[arg-type]

    async def test_put_writes_raises(self) -> None:
        saver = TortoiseCheckpointSaver()
        with pytest.raises(NotImplementedError):
            saver.put_writes({}, [], "t1")  # type: ignore[arg-type]

    async def test_delete_thread_raises(self) -> None:
        saver = TortoiseCheckpointSaver()
        with pytest.raises(NotImplementedError):
            saver.delete_thread("t1")


# ==================== aput / aget_tuple ====================


class TestAsyncPutAndGet:
    async def test_aput_and_aget_tuple(self) -> None:
        """Save a checkpoint and retrieve it by exact config."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        checkpoint = _make_checkpoint(checkpoint_id=cp_id)
        metadata = _make_metadata()

        result_config = await saver.aput(config, checkpoint, metadata, {})
        assert result_config["configurable"]["thread_id"] == thread_id
        assert result_config["configurable"]["checkpoint_id"] == cp_id

        # Retrieve
        retrieved = await saver.aget_tuple(result_config)
        assert retrieved is not None
        assert retrieved.config["configurable"]["checkpoint_id"] == cp_id
        assert retrieved.checkpoint["id"] == cp_id
        assert retrieved.metadata["source"] == "input"
        assert retrieved.parent_config is None

    async def test_aput_with_parent(self) -> None:
        """Child checkpoint should reference its parent."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id_1 = str(uuid.uuid4())
        cp_id_2 = str(uuid.uuid4())

        # Put parent
        config1 = _make_config(thread_id)
        await saver.aput(
            config1, _make_checkpoint(checkpoint_id=cp_id_1), _make_metadata(), {}
        )

        # Put child referencing parent
        config2 = _make_config(thread_id, checkpoint_id=cp_id_1)
        result = await saver.aput(
            config2,
            _make_checkpoint(checkpoint_id=cp_id_2),
            _make_metadata(source="loop", step=1),
            {},
        )

        retrieved = await saver.aget_tuple(result)
        assert retrieved is not None
        assert retrieved.parent_config is not None
        assert retrieved.parent_config["configurable"]["checkpoint_id"] == cp_id_1
        assert retrieved.metadata["source"] == "loop"

    async def test_aget_tuple_not_found(self) -> None:
        """Non-existent checkpoint should return None."""
        saver = TortoiseCheckpointSaver()
        config = _make_config("nonexistent-thread", checkpoint_id="nonexistent-cp")
        result = await saver.aget_tuple(config)
        assert result is None

    async def test_aget_tuple_latest(self) -> None:
        """Without checkpoint_id, should return the latest checkpoint."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())

        # Use sortable IDs so ordering is deterministic
        cp_id_1 = "00000000-0000-0000-0000-000000000001"
        cp_id_2 = "00000000-0000-0000-0000-000000000002"

        config = _make_config(thread_id)
        meta = _make_metadata()
        await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id_1), meta, {})
        await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id_2), meta, {})

        latest = await saver.aget_tuple(_make_config(thread_id))
        assert latest is not None
        assert latest.checkpoint["id"] == cp_id_2

    async def test_aput_overwrite_checkpoint(self) -> None:
        """Putting a checkpoint with the same ID should update it."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        cp = _make_checkpoint(checkpoint_id=cp_id)
        await saver.aput(config, cp, _make_metadata(source="input", step=0), {})

        # Overwrite
        await saver.aput(config, cp, _make_metadata(source="loop", step=1), {})

        retrieved = await saver.aget_tuple(_make_config(thread_id, checkpoint_id=cp_id))
        assert retrieved is not None
        assert retrieved.metadata["source"] == "loop"
        assert retrieved.metadata["step"] == 1


# ==================== alist ====================


class TestAsyncList:
    async def test_alist_empty(self) -> None:
        """Listing with no matching checkpoints should yield nothing."""
        saver = TortoiseCheckpointSaver()
        config = _make_config("nonexistent-thread")
        results = [cp async for cp in saver.alist(config)]
        assert results == []

    async def test_alist_basic(self) -> None:
        """Should return all checkpoints for a thread, ordered desc."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)
        meta = _make_metadata()

        cp_ids = []
        for i in range(3):
            cp_id = f"00000000-0000-0000-0000-00000000000{i}"
            await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id), meta, {})
            cp_ids.append(cp_id)

        results = [cp async for cp in saver.alist(config)]
        assert len(results) == 3
        # Descending order
        assert results[0].checkpoint["id"] == cp_ids[2]
        assert results[1].checkpoint["id"] == cp_ids[1]
        assert results[2].checkpoint["id"] == cp_ids[0]

    async def test_alist_with_limit(self) -> None:
        """Limit should cap the number of returned checkpoints."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)
        meta = _make_metadata()

        for i in range(5):
            cp_id = f"00000000-0000-0000-0000-00000000000{i}"
            await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id), meta, {})

        results = [cp async for cp in saver.alist(config, limit=2)]
        assert len(results) == 2

    async def test_alist_with_before(self) -> None:
        """Only checkpoints before the given ID should be returned."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)
        meta = _make_metadata()

        cp_ids = []
        for i in range(3):
            cp_id = f"00000000-0000-0000-0000-00000000000{i}"
            await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id), meta, {})
            cp_ids.append(cp_id)

        before_config = _make_config(thread_id, checkpoint_id=cp_ids[2])
        results = [cp async for cp in saver.alist(config, before=before_config)]
        assert len(results) == 2
        assert all(r.checkpoint["id"] < cp_ids[2] for r in results)

    async def test_alist_with_none_config(self) -> None:
        """Passing None config should list all checkpoints."""
        saver = TortoiseCheckpointSaver()
        # Should not raise
        results = [cp async for cp in saver.alist(None)]
        assert isinstance(results, list)

    async def test_alist_with_checkpoint_ns(self) -> None:
        """Should filter by checkpoint namespace when provided."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        meta = _make_metadata()

        # Put in namespace "ns1"
        config_ns1 = _make_config(thread_id, checkpoint_ns="ns1")
        cp_id_1 = str(uuid.uuid4())
        await saver.aput(config_ns1, _make_checkpoint(checkpoint_id=cp_id_1), meta, {})

        # Put in namespace "ns2"
        config_ns2 = _make_config(thread_id, checkpoint_ns="ns2")
        cp_id_2 = str(uuid.uuid4())
        await saver.aput(config_ns2, _make_checkpoint(checkpoint_id=cp_id_2), meta, {})

        # List ns1 only
        results = [cp async for cp in saver.alist(config_ns1)]
        assert len(results) == 1
        assert results[0].checkpoint["id"] == cp_id_1

    async def test_alist_with_checkpoint_id_filter(self) -> None:
        """Should filter by checkpoint_id from config."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        meta = _make_metadata()
        config = _make_config(thread_id)

        cp_id_1 = str(uuid.uuid4())
        cp_id_2 = str(uuid.uuid4())
        await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id_1), meta, {})
        await saver.aput(config, _make_checkpoint(checkpoint_id=cp_id_2), meta, {})

        # Filter to specific checkpoint_id
        config_with_id = _make_config(thread_id, checkpoint_id=cp_id_1)
        results = [cp async for cp in saver.alist(config_with_id)]
        assert len(results) == 1
        assert results[0].checkpoint["id"] == cp_id_1

    async def test_alist_with_metadata_filter_single_key(self) -> None:
        """Should filter checkpoints by a single metadata key-value pair."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)

        cp_id_1 = str(uuid.uuid4())
        cp_id_2 = str(uuid.uuid4())
        cp_id_3 = str(uuid.uuid4())

        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_1),
            _make_metadata(source="input", step=0),
            {},
        )
        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_2),
            _make_metadata(source="loop", step=1),
            {},
        )
        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_3),
            _make_metadata(source="loop", step=2),
            {},
        )

        # Filter by source == "loop"
        results = [cp async for cp in saver.alist(config, filter={"source": "loop"})]
        assert len(results) == 2
        assert all(r.metadata["source"] == "loop" for r in results)

    async def test_alist_with_metadata_filter_multiple_keys(self) -> None:
        """Should filter checkpoints by multiple metadata key-value pairs."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)

        cp_id_1 = str(uuid.uuid4())
        cp_id_2 = str(uuid.uuid4())
        cp_id_3 = str(uuid.uuid4())

        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_1),
            _make_metadata(source="loop", step=1),
            {},
        )
        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_2),
            _make_metadata(source="loop", step=2),
            {},
        )
        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=cp_id_3),
            _make_metadata(source="input", step=1),
            {},
        )

        # Filter by source == "loop" AND step == 2
        results = [
            cp
            async for cp in saver.alist(config, filter={"source": "loop", "step": 2})
        ]
        assert len(results) == 1
        assert results[0].checkpoint["id"] == cp_id_2
        assert results[0].metadata["source"] == "loop"
        assert results[0].metadata["step"] == 2

    async def test_alist_with_metadata_filter_no_match(self) -> None:
        """Metadata filter that matches nothing should yield empty results."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        config = _make_config(thread_id)

        await saver.aput(
            config,
            _make_checkpoint(checkpoint_id=str(uuid.uuid4())),
            _make_metadata(source="input", step=0),
            {},
        )

        results = [
            cp
            async for cp in saver.alist(config, filter={"source": "nonexistent"})
        ]
        assert results == []


# ==================== aput_writes ====================


class TestAsyncPutWrites:
    async def test_aput_writes(self) -> None:
        """Writes should be stored in the database."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        await saver.aput(
            config, _make_checkpoint(checkpoint_id=cp_id), _make_metadata(), {}
        )

        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        writes: list[tuple[str, t.Any]] = [
            ("messages", {"role": "assistant", "content": "hi"}),
        ]
        await saver.aput_writes(write_config, writes, task_id="task-1")

        db_writes = await CheckpointWrite.filter(
            thread_id=thread_id, checkpoint_id=cp_id
        ).all()
        assert len(db_writes) == 1
        assert db_writes[0].task_id == "task-1"
        assert db_writes[0].channel == "messages"

    async def test_aput_writes_appear_in_pending_writes(self) -> None:
        """Writes should be visible in pending_writes of aget_tuple."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        result_config = await saver.aput(
            config, _make_checkpoint(checkpoint_id=cp_id), _make_metadata(), {}
        )

        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        writes: list[tuple[str, t.Any]] = [
            ("messages", "hello"),
            ("output", "world"),
        ]
        await saver.aput_writes(write_config, writes, task_id="task-1")

        retrieved = await saver.aget_tuple(result_config)
        assert retrieved is not None
        assert len(retrieved.pending_writes) == 2

    async def test_aput_writes_insert_ignore_duplicate(self) -> None:
        """Inserting same write twice should not duplicate it."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        await saver.aput(
            config, _make_checkpoint(checkpoint_id=cp_id), _make_metadata(), {}
        )

        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        writes: list[tuple[str, t.Any]] = [("messages", "hello")]
        await saver.aput_writes(write_config, writes, task_id="task-1")
        # Write again — should not raise or duplicate
        await saver.aput_writes(write_config, writes, task_id="task-1")

        db_writes = await CheckpointWrite.filter(
            thread_id=thread_id, checkpoint_id=cp_id
        ).all()
        assert len(db_writes) == 1

    async def test_aput_writes_with_task_path(self) -> None:
        """task_path should be stored correctly."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        await saver.aput(
            config, _make_checkpoint(checkpoint_id=cp_id), _make_metadata(), {}
        )

        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        writes: list[tuple[str, t.Any]] = [("output", "result")]
        await saver.aput_writes(
            write_config, writes, task_id="task-1", task_path="node:step1"
        )

        db_write = await CheckpointWrite.filter(
            thread_id=thread_id, checkpoint_id=cp_id
        ).first()
        assert db_write is not None
        assert db_write.task_path == "node:step1"

    async def test_aput_writes_upsert_path(self) -> None:
        """Writes with channels in WRITES_IDX_MAP should use upsert."""
        if not WRITES_IDX_MAP:
            pytest.skip("WRITES_IDX_MAP is empty, cannot test upsert path")

        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        await saver.aput(
            config, _make_checkpoint(checkpoint_id=cp_id), _make_metadata(), {}
        )

        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        # Pick a channel from WRITES_IDX_MAP
        upsert_channel = next(iter(WRITES_IDX_MAP))
        writes: list[tuple[str, t.Any]] = [(upsert_channel, "value1")]
        await saver.aput_writes(write_config, writes, task_id="task-1")

        # Upsert again with different value — should update, not duplicate
        writes_updated: list[tuple[str, t.Any]] = [(upsert_channel, "value2")]
        await saver.aput_writes(write_config, writes_updated, task_id="task-1")

        db_writes = await CheckpointWrite.filter(
            thread_id=thread_id, checkpoint_id=cp_id, task_id="task-1"
        ).all()
        assert len(db_writes) == 1


# ==================== adelete_thread ====================


class TestAsyncDeleteThread:
    async def test_adelete_thread(self) -> None:
        """Deleting a thread should remove checkpoints, blobs, and writes."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        checkpoint = _make_checkpoint(
            checkpoint_id=cp_id,
            channel_values={"messages": [{"role": "user", "content": "hi"}]},
            channel_versions={"messages": "1.0"},
        )
        await saver.aput(config, checkpoint, _make_metadata(), {"messages": "1.0"})

        # Add writes
        write_config = _make_config(thread_id, checkpoint_id=cp_id)
        await saver.aput_writes(write_config, [("output", "test")], task_id="task-1")

        # Verify data exists
        assert await CheckpointModel.filter(thread_id=thread_id).exists()
        assert await CheckpointBlob.filter(thread_id=thread_id).exists()
        assert await CheckpointWrite.filter(thread_id=thread_id).exists()

        # Delete
        await saver.adelete_thread(thread_id)

        # Verify all data is gone
        assert not await CheckpointModel.filter(thread_id=thread_id).exists()
        assert not await CheckpointBlob.filter(thread_id=thread_id).exists()
        assert not await CheckpointWrite.filter(thread_id=thread_id).exists()

    async def test_adelete_nonexistent_thread(self) -> None:
        """Deleting a non-existent thread should not raise."""
        saver = TortoiseCheckpointSaver()
        await saver.adelete_thread("nonexistent-thread-id")


# ==================== Blob Channel Values ====================


class TestAsyncPutWithBlobs:
    async def test_aput_with_blob_channel_values(self) -> None:
        """Complex channel values should be stored as blobs and restored."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        messages = [{"role": "user", "content": "hello"}]
        config = _make_config(thread_id)
        checkpoint = _make_checkpoint(
            checkpoint_id=cp_id,
            channel_values={
                "messages": messages,
                "count": 42,  # simple int stays inline
            },
            channel_versions={"messages": "1.0", "count": "1.0"},
        )
        new_versions = {"messages": "1.0", "count": "1.0"}
        result_config = await saver.aput(
            config, checkpoint, _make_metadata(), new_versions
        )

        retrieved = await saver.aget_tuple(result_config)
        assert retrieved is not None
        assert retrieved.checkpoint["channel_values"]["messages"] == messages
        assert retrieved.checkpoint["channel_values"]["count"] == 42

    async def test_blob_stored_in_db(self) -> None:
        """Verify that blob data is actually persisted in CheckpointBlob table."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        checkpoint = _make_checkpoint(
            checkpoint_id=cp_id,
            channel_values={"data": {"key": "value"}},
            channel_versions={"data": "1.0"},
        )
        await saver.aput(config, checkpoint, _make_metadata(), {"data": "1.0"})

        blob = await CheckpointBlob.filter(
            thread_id=thread_id, channel="data", version="1.0"
        ).first()
        assert blob is not None
        assert blob.blob is not None
        assert blob.type != "empty"

    async def test_inline_values_not_in_blobs(self) -> None:
        """Simple values (int, str, bool, None) should stay inline, not in blobs."""
        saver = TortoiseCheckpointSaver()
        thread_id = str(uuid.uuid4())
        cp_id = str(uuid.uuid4())

        config = _make_config(thread_id)
        checkpoint = _make_checkpoint(
            checkpoint_id=cp_id,
            channel_values={
                "name": "alice",
                "score": 100,
                "active": True,
                "extra": None,
            },
            channel_versions={
                "name": "1.0",
                "score": "1.0",
                "active": "1.0",
                "extra": "1.0",
            },
        )
        # Only pass new_versions for inline values — they won't create blobs
        await saver.aput(config, checkpoint, _make_metadata(), {})

        blobs = await CheckpointBlob.filter(thread_id=thread_id).all()
        assert len(blobs) == 0
