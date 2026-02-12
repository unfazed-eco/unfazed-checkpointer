from unfazed.serializer import Serializer

from . import models as m


class CheckpointSerializer(Serializer):
    class Meta:
        model = m.Checkpoint
        exclude = ["checkpoint_ns_hash"]


class CheckpointBlobSerializer(Serializer):
    class Meta:
        model = m.CheckpointBlob
        exclude = ["checkpoint_ns_hash", "blob"]


class CheckpointWriteSerializer(Serializer):
    class Meta:
        model = m.CheckpointWrite
        exclude = ["checkpoint_ns_hash", "blob"]


class CheckpointMigrationSerializer(Serializer):
    class Meta:
        model = m.CheckpointMigration
