import os
from pathlib import Path

import aiomysql
import pytest


@pytest.fixture
def mysql_url():
    return prepare_mysql


async def prepare_mysql():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set TEST_DATABASE_URL to run MySQL tests")
    from agent_gateway.config import mysql_parameters

    config = mysql_parameters(dsn)
    if config["db"] != "agent_gateway_test":
        pytest.fail("TEST_DATABASE_URL must use agent_gateway_test")
    root = os.getenv("TEST_DATABASE_ROOT_URL", "mysql://root:agw-root@127.0.0.1:3306/")
    bootstrap = mysql_parameters(root, database_required=False)
    if (config["host"], config["port"]) != (bootstrap["host"], bootstrap["port"]):
        pytest.fail("test and bootstrap connections must target the same server")
    connection = await aiomysql.connect(**bootstrap, autocommit=True)
    try:
        async with connection.cursor() as cursor:
            await cursor.execute("CREATE DATABASE IF NOT EXISTS agent_gateway_test CHARACTER SET utf8mb4")
            await cursor.execute("GRANT ALL ON agent_gateway_test.* TO %s@'%%'", (config["user"],))
            await cursor.execute("USE agent_gateway_test")
            migration = (Path(__file__).parents[2] / "migrations" / "001_init.sql").read_text()
            for table in ("prompt_template", "run", "trace"):
                await cursor.execute(f"DROP TABLE IF EXISTS `{table}`")
            for statement in migration.split(";"):
                if statement.strip():
                    await cursor.execute(statement)
    finally:
        connection.close()
    return dsn
