from unfazed_checkpointer import admin as a
from unfazed_checkpointer import serializers as s


async def test_checkpoint_admin() -> None:
    """Test the checkpoint admin.

    make sure the admin can be serialized
    """
    checkpoint_admin = a.CheckpointAdmin()
    checkpoint_admin.serializer = s.CheckpointSerializer
    assert checkpoint_admin.to_serialize() is not None

    checkpoint_blob_admin = a.CheckpointBlobAdmin()
    checkpoint_blob_admin.serializer = s.CheckpointBlobSerializer
    assert checkpoint_blob_admin.to_serialize() is not None

    checkpoint_write_admin = a.CheckpointWriteAdmin()
    checkpoint_write_admin.serializer = s.CheckpointWriteSerializer
    assert checkpoint_write_admin.to_serialize() is not None

    checkpoint_migration_admin = a.CheckpointMigrationAdmin()
    checkpoint_migration_admin.serializer = s.CheckpointMigrationSerializer
    assert checkpoint_migration_admin.to_serialize() is not None
