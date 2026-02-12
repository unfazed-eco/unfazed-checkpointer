import logging
import os
import sys
import typing as t

import pytest
from pytest import Item
from pytest_asyncio import is_async_test
from tortoise import Tortoise
from tortoise.connection import connections
from unfazed.core import Unfazed

logger = logging.getLogger("unfazed.checkpointer")


# dont need decorate test functions with pytest.mark.asyncio
def pytest_collection_modifyitems(items: t.List[Item]) -> None:
    pytest_asyncio_tests = (item for item in items if is_async_test(item))
    function_scope_marker = pytest.mark.asyncio(loop_scope="function")
    for async_test in pytest_asyncio_tests:
        async_test.add_marker(function_scope_marker, append=False)


# create a global unfazed
# use this fixture in your test functions
@pytest.fixture(autouse=True, scope="function")
async def unfazed() -> t.AsyncGenerator[Unfazed, None]:

    root_path = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(root_path)
    os.environ.setdefault("UNFAZED_SETTINGS_MODULE", "tests.pytestproj.entry.settings")
    unfazed = Unfazed(silent=True)
    await unfazed.setup()

    conn = connections.get("default")
    if os.getenv("DISABLE_DB_CREATE", "false") == "false":
        await conn.db_create()
    logger.info("Database created")
    await Tortoise.generate_schemas()
    logger.info("Schemas generated")

    yield unfazed

    await Tortoise._drop_databases()
