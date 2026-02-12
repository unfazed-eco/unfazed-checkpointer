"""
TortoiseCheckpointSaver - A LangGraph checkpoint saver using Tortoise ORM.

This module implements the BaseCheckpointSaver interface for LangGraph,
storing checkpoints in a database using Tortoise ORM models.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import typing as t
from collections.abc import AsyncIterator, Iterator, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from unfazed_checkpointer.models import Checkpoint as CheckpointModel
from unfazed_checkpointer.models import CheckpointBlob, CheckpointWrite

MetadataInput = t.Optional[dict[str, t.Any]]

logger = logging.getLogger("checkpointer")


def _md5_hash(value: str) -> bytes:
    """Generate MD5 hash of a string, returning raw bytes."""
    return hashlib.md5(value.encode()).digest()


class TortoiseCheckpointSaver(BaseCheckpointSaver[str]):
    """
    Asynchronous checkpointer that stores checkpoints using Tortoise ORM.

    This implementation provides persistence for LangGraph workflows
    using Tortoise ORM models for database operations.
    """

    jsonplus_serde = JsonPlusSerializer()

    def __init__(
        self,
        serde: SerializerProtocol | None = None,
    ) -> None:
        """
        Initialize the TortoiseCheckpointSaver.

        Args:
            serde: Optional serializer protocol for custom serialization.
        """
        super().__init__(serde=serde)
        self.lock = asyncio.Lock()

    # ==================== Version Management ====================

    def get_next_version(self, current: str | None, channel: None) -> str:
        """
        Generate the next version string for a channel.

        Args:
            current: The current version string or None.
            channel: Unused, kept for interface compatibility.

        Returns:
            A new version string in format "version.random".
        """
        logger.info(
            f"function: get_next_version, Getting next version for current: {current}, channel: {channel}"
        )
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    # ==================== Serialization Helpers ====================

    def _load_metadata(self, metadata: str | dict) -> CheckpointMetadata:
        """Load metadata from stored format."""
        if isinstance(metadata, dict):
            return CheckpointMetadata(**metadata)
        else:
            return CheckpointMetadata(**json.loads(metadata))

    def _dump_metadata(self, metadata: CheckpointMetadata) -> str:
        """Dump metadata to stored format."""
        return json.dumps(metadata)

    def _load_blobs(
        self, blob_values: list[tuple[str, str, bytes | None]]
    ) -> dict[str, t.Any]:
        """Load blob values from stored format."""
        if not blob_values:
            return {}
        return {
            k: self.serde.loads_typed((t_, v))
            for k, t_, v in blob_values
            if t_ != "empty" and v is not None
        }

    def _dump_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        values: dict[str, t.Any],
        versions: ChannelVersions,
    ) -> list[dict[str, t.Any]]:
        """
        Prepare blob data for storage.

        Returns a list of dicts ready to create CheckpointBlob models.
        """
        if not versions:
            return []

        result = []
        for k, ver in versions.items():
            if k in values:
                type_, blob = self.serde.dumps_typed(values[k])
            else:
                type_, blob = "empty", None

            result.append(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_ns_hash": _md5_hash(checkpoint_ns),
                    "channel": k,
                    "version": str(ver),
                    "type": type_,
                    "blob": blob,
                }
            )
        return result

    def _load_writes(
        self, writes: list[tuple[str, str, str, bytes]]
    ) -> list[tuple[str, str, t.Any]]:
        """Load pending writes from stored format."""
        return (
            [
                (tid, channel, self.serde.loads_typed((t_, v)))
                for tid, channel, t_, v in writes
            ]
            if writes
            else []
        )

    def _dump_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        writes: Sequence[tuple[str, t.Any]],
    ) -> list[dict[str, t.Any]]:
        """
        Prepare writes data for storage.

        Returns a list of dicts ready to create CheckpointWrite models.
        """
        result = []
        for idx, (channel, value) in enumerate(writes):
            type_, blob = self.serde.dumps_typed(value)
            result.append(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_ns_hash": _md5_hash(checkpoint_ns),
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": WRITES_IDX_MAP.get(channel, idx),
                    "channel": channel,
                    "type": type_,
                    "blob": blob,
                }
            )
        return result

    # ==================== Async Interface ====================

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, t.Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """
        List checkpoints from the database asynchronously.

        Args:
            config: Base configuration for filtering checkpoints.
            filter: Additional filtering criteria for metadata.
            before: If provided, only checkpoints before the specified checkpoint ID are returned.
            limit: Maximum number of checkpoints to return.

        Yields:
            CheckpointTuple: Matching checkpoint tuples.
        """
        logger.info(
            f"function: alist, Listing checkpoints for config: {config}, filter: {filter}, before: {before}, limit: {limit}"
        )
        query = CheckpointModel.all()

        # Apply filters based on config
        if config:
            thread_id = config["configurable"]["thread_id"]
            query = query.filter(thread_id=thread_id)

            checkpoint_ns = config["configurable"].get("checkpoint_ns")
            if checkpoint_ns is not None:
                query = query.filter(checkpoint_ns_hash=_md5_hash(checkpoint_ns))

            if checkpoint_id := get_checkpoint_id(config):
                query = query.filter(checkpoint_id=checkpoint_id)

        # Apply before filter
        if before is not None:
            before_id = get_checkpoint_id(before)
            if before_id:
                query = query.filter(checkpoint_id__lt=before_id)

        # Order and limit
        query = query.order_by("-checkpoint_id")
        if limit:
            query = query.limit(limit)

        checkpoints = await query

        if not checkpoints:
            return

        # Apply metadata filter in Python (MySQL does not support JSONField lookup well)
        if filter:
            checkpoints = [
                cp
                for cp in checkpoints
                if all(cp.metadata.get(k) == v for k, v in filter.items())
            ]

        # Process each checkpoint
        for cp in checkpoints:
            # Load channel values from blobs
            channel_values = await self._load_channel_values_for_checkpoint(cp)

            # Load pending writes
            pending_writes = await self._load_pending_writes_for_checkpoint(cp)

            yield self._build_checkpoint_tuple(
                cp, cp.checkpoint, channel_values, pending_writes
            )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """
        Get a checkpoint tuple from the database asynchronously.

        Args:
            config: The config to use for retrieving the checkpoint.

        Returns:
            The retrieved checkpoint tuple, or None if not found.
        """
        logger.info(
            f"function: aget_tuple, Getting checkpoint tuple for config: {config}"
        )

        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        query = CheckpointModel.filter(
            thread_id=thread_id,
            checkpoint_ns_hash=_md5_hash(checkpoint_ns),
        )

        if checkpoint_id:
            query = query.filter(checkpoint_id=checkpoint_id)
        else:
            query = query.order_by("-checkpoint_id").limit(1)

        cp = await query.first()
        if cp is None:
            return None

        # Load channel values from blobs
        channel_values = await self._load_channel_values_for_checkpoint(cp)

        # Load pending writes
        pending_writes = await self._load_pending_writes_for_checkpoint(cp)

        return self._build_checkpoint_tuple(
            cp, cp.checkpoint, channel_values, pending_writes
        )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """
        Save a checkpoint to the database asynchronously.

        Args:
            config: The config to associate with the checkpoint.
            checkpoint: The checkpoint to save.
            metadata: Additional metadata to save with the checkpoint.
            new_versions: New channel versions as of this write.

        Returns:
            Updated configuration after storing the checkpoint.
        """
        logger.info(
            f"function: aput, Saving checkpoint for config: {config}, checkpoint: {checkpoint}, metadata: {metadata}, new_versions: {new_versions}"
        )

        configurable = config["configurable"].copy()
        thread_id = configurable.pop("thread_id")
        checkpoint_ns = configurable.pop("checkpoint_ns", "")
        parent_checkpoint_id = configurable.pop("checkpoint_id", None)

        copy = checkpoint.copy()
        copy["channel_values"] = copy["channel_values"].copy()

        next_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

        # Separate blob values from inline values
        blob_values = {}
        for k, v in checkpoint["channel_values"].items():
            if v is None or isinstance(v, (str, int, float, bool)):
                pass
            else:
                blob_values[k] = copy["channel_values"].pop(k)

        async with self.lock:
            # Save blobs
            if blob_versions := {
                k: v for k, v in new_versions.items() if k in blob_values
            }:
                blob_data = await asyncio.to_thread(
                    self._dump_blobs,
                    thread_id,
                    checkpoint_ns,
                    blob_values,
                    blob_versions,
                )
                for bd in blob_data:
                    await CheckpointBlob.update_or_create(
                        defaults={"type": bd["type"], "blob": bd["blob"]},
                        thread_id=bd["thread_id"],
                        checkpoint_ns_hash=bd["checkpoint_ns_hash"],
                        channel=bd["channel"],
                        version=bd["version"],
                    )

            # Save checkpoint
            checkpoint_metadata = get_checkpoint_metadata(config, metadata)

            await CheckpointModel.update_or_create(
                defaults={
                    "checkpoint_ns": checkpoint_ns,
                    "parent_checkpoint_id": parent_checkpoint_id,
                    "checkpoint": copy,
                    "metadata": checkpoint_metadata,
                },
                thread_id=thread_id,
                checkpoint_ns_hash=_md5_hash(checkpoint_ns),
                checkpoint_id=checkpoint["id"],
            )

        return t.cast(RunnableConfig, next_config)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, t.Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """
        Store intermediate writes linked to a checkpoint asynchronously.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store, each as (channel, value) pair.
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.
        """
        logger.info(
            f"function: aput_writes, Saving writes for config: {config}, writes: {writes}, task_id: {task_id}, task_path: {task_path}"
        )

        write_data = await asyncio.to_thread(
            self._dump_writes,
            config["configurable"]["thread_id"],
            config["configurable"]["checkpoint_ns"],
            config["configurable"]["checkpoint_id"],
            task_id,
            task_path,
            writes,
        )

        use_upsert = all(w[0] in WRITES_IDX_MAP for w in writes)

        async with self.lock:
            for wd in write_data:
                if use_upsert:
                    await CheckpointWrite.update_or_create(
                        defaults={
                            "checkpoint_ns": wd["checkpoint_ns"],
                            "task_path": wd["task_path"],
                            "channel": wd["channel"],
                            "type": wd["type"],
                            "blob": wd["blob"],
                        },
                        thread_id=wd["thread_id"],
                        checkpoint_ns_hash=wd["checkpoint_ns_hash"],
                        checkpoint_id=wd["checkpoint_id"],
                        task_id=wd["task_id"],
                        idx=wd["idx"],
                    )
                else:
                    # Insert ignore - check if exists first
                    exists = await CheckpointWrite.filter(
                        thread_id=wd["thread_id"],
                        checkpoint_ns_hash=wd["checkpoint_ns_hash"],
                        checkpoint_id=wd["checkpoint_id"],
                        task_id=wd["task_id"],
                        idx=wd["idx"],
                    ).exists()
                    if not exists:
                        await CheckpointWrite.create(**wd)

    async def adelete_thread(self, thread_id: str) -> None:
        """
        Delete all checkpoints and writes associated with a thread ID.

        Args:
            thread_id: The thread ID to delete.
        """
        logger.info(f"function: adelete_thread, Deleting thread: {thread_id}")

        async with self.lock:
            await CheckpointModel.filter(thread_id=thread_id).delete()
            await CheckpointBlob.filter(thread_id=thread_id).delete()
            await CheckpointWrite.filter(thread_id=thread_id).delete()

    # ==================== Sync Interface ====================

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, t.Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError(
            "Synchronous calls are not supported, use ainvoke instead"
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError(
            "Synchronous calls are not supported, use ainvoke instead"
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError(
            "Synchronous calls are not supported, use ainvoke instead"
        )

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, t.Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError(
            "Synchronous calls are not supported, use ainvoke instead"
        )

    def delete_thread(self, thread_id: str) -> None:
        raise NotImplementedError(
            "Synchronous calls are not supported, use ainvoke instead"
        )

    # ==================== Internal Helpers ====================

    async def _load_channel_values_for_checkpoint(
        self, cp: CheckpointModel
    ) -> t.List[tuple[str, str, bytes | None]]:
        """Load channel values (blobs) for a checkpoint."""
        checkpoint_data = cp.checkpoint

        channel_versions = checkpoint_data.get("channel_versions", {})
        if not channel_versions:
            return []

        result: t.List[tuple[str, str, bytes | None]] = []
        for channel, version in channel_versions.items():
            blob = await CheckpointBlob.filter(
                thread_id=cp.thread_id,
                checkpoint_ns_hash=cp.checkpoint_ns_hash,
                channel=channel,
                version=str(version),
            ).first()

            if blob:
                result.append((blob.channel, blob.type, blob.blob))

        return result

    async def _load_pending_writes_for_checkpoint(
        self, cp: CheckpointModel
    ) -> t.List[tuple[str, str, str, bytes]]:
        """Load pending writes for a checkpoint."""
        writes = await CheckpointWrite.filter(
            thread_id=cp.thread_id,
            checkpoint_ns_hash=cp.checkpoint_ns_hash,
            checkpoint_id=cp.checkpoint_id,
        ).order_by("task_id", "idx")

        return [
            (w.task_id, w.channel, w.type, w.blob)
            for w in writes
            if w.type is not None and w.blob is not None
        ]

    def _build_checkpoint_tuple(
        self,
        cp: CheckpointModel,
        checkpoint_data: dict[str, t.Any],
        channel_values: t.List[tuple[str, str, bytes | None]],
        pending_writes: t.List[tuple[str, str, str, bytes]],
    ) -> CheckpointTuple:
        """Build a CheckpointTuple from loaded data."""
        metadata: t.Any = cp.metadata

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": cp.thread_id,
                    "checkpoint_ns": cp.checkpoint_ns,
                    "checkpoint_id": cp.checkpoint_id,
                }
            },
            checkpoint=t.cast(
                Checkpoint,
                {
                    **checkpoint_data,
                    "channel_values": {
                        **checkpoint_data.get("channel_values", {}),
                        **self._load_blobs(channel_values),
                    },
                },
            ),
            metadata=self._load_metadata(metadata)
            if isinstance(metadata, str)
            else metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": cp.thread_id,
                        "checkpoint_ns": cp.checkpoint_ns,
                        "checkpoint_id": cp.parent_checkpoint_id,
                    }
                }
                if cp.parent_checkpoint_id
                else None
            ),
            pending_writes=self._load_writes(pending_writes),
        )
