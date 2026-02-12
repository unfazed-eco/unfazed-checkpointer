from unfazed.contrib.admin.registry import ModelAdmin, register

from . import serializers as s


@register(s.CheckpointSerializer)
class CheckpointAdmin(ModelAdmin):
    list_display = [
        "id",
        "thread_id",
        "checkpoint_id",
        "checkpoint_ns",
        "type",
        "created_at",
        "updated_at",
        "metadata",
        "checkpoint",
        "parent_checkpoint_id",
    ]

    detail_display = [
        "id",
        "thread_id",
        "checkpoint_id",
        "checkpoint_ns",
        "type",
        "created_at",
        "updated_at",
        "metadata",
        "checkpoint",
        "parent_checkpoint_id",
    ]

    datetime_fields = ["created_at", "updated_at"]
    json_fields = ["metadata", "checkpoint"]
    readonly_fields = ["id", "created_at", "updated_at"]

    can_add = False


@register(s.CheckpointBlobSerializer)
class CheckpointBlobAdmin(ModelAdmin):
    list_display = [
        "id",
        "thread_id",
        "checkpoint_ns",
        "channel",
        "version",
        "type",
        "created_at",
        "updated_at",
    ]

    detail_display = [
        "id",
        "thread_id",
        "checkpoint_ns",
        "channel",
        "version",
        "type",
        "created_at",
        "updated_at",
    ]

    readonly_fields = ["id"]
    datetime_fields = ["created_at", "updated_at"]
    can_add = False


@register(s.CheckpointWriteSerializer)
class CheckpointWriteAdmin(ModelAdmin):
    list_display = [
        "id",
        "thread_id",
        "checkpoint_ns",
        "checkpoint_id",
        "task_id",
        "task_path",
        "idx",
        "channel",
        "type",
    ]

    detail_display = [
        "id",
        "thread_id",
        "checkpoint_ns",
        "checkpoint_id",
        "task_id",
        "task_path",
        "idx",
        "channel",
        "type",
    ]

    readonly_fields = ["id"]
    can_add = False


@register(s.CheckpointMigrationSerializer)
class CheckpointMigrationAdmin(ModelAdmin):
    list_display = ["id", "v", "created_at"]

    datetime_fields = ["created_at"]
    can_add = False
