import time

from tortoise import Model, fields


class BaseModel(Model):
    id = fields.IntField(primary_key=True)
    created_at = fields.IntField(default=lambda: int(time.time()))
    updated_at = fields.IntField(default=lambda: int(time.time()))

    class Meta:
        abstract = True


class CheckpointMigration(BaseModel):
    """
    Tracks migration versions for the checkpoint system.
    """

    v = fields.IntField(db_index=True)

    class Meta:
        table: str = "checkpoint_migrations"


class Checkpoint(BaseModel):
    """
    Stores checkpoint data for LangGraph workflows.

    """

    thread_id = fields.CharField(max_length=150, db_index=True)
    checkpoint_ns = fields.TextField(default="")
    checkpoint_ns_hash = fields.BinaryField(max_length=16, null=True)
    checkpoint_id = fields.CharField(max_length=150, db_index=True)
    parent_checkpoint_id = fields.CharField(max_length=150, null=True, default=None)
    type = fields.CharField(max_length=150, null=True, default=None)
    checkpoint = fields.JSONField()
    metadata = fields.JSONField(default={})

    class Meta:
        table: str = "checkpoints"
        unique_together = (("thread_id", "checkpoint_id"),)


class CheckpointBlob(BaseModel):
    """
    Stores binary blob data associated with checkpoints.
    """

    thread_id = fields.CharField(max_length=150, db_index=True)
    checkpoint_ns = fields.TextField(default="")
    checkpoint_ns_hash = fields.BinaryField(max_length=16, null=True)
    channel = fields.CharField(max_length=150)
    version = fields.CharField(max_length=150)
    type = fields.CharField(max_length=150)
    blob = fields.BinaryField(null=True)

    class Meta:
        table: str = "checkpoint_blobs"
        unique_together = (("thread_id", "channel", "version"),)


class CheckpointWrite(Model):
    """
    Stores pending writes for checkpoints.

    Primary Key: (thread_id, checkpoint_ns_hash, checkpoint_id, task_id, idx)
    """

    id = fields.BigIntField(pk=True)

    thread_id = fields.CharField(max_length=150, db_index=True)
    checkpoint_ns = fields.TextField(default="")
    checkpoint_ns_hash = fields.BinaryField(max_length=16, null=True)
    checkpoint_id = fields.CharField(max_length=150, db_index=True)
    task_id = fields.CharField(max_length=150)
    task_path = fields.TextField(default="")
    idx = fields.IntField()
    channel = fields.CharField(max_length=150)
    type = fields.CharField(max_length=150, null=True, default=None)
    blob = fields.BinaryField()

    class Meta:
        table: str = "checkpoint_writes"
        unique_together = (("thread_id", "checkpoint_id", "task_id", "idx"),)
