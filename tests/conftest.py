"""
Pytest 公共配置：把项目根目录加入 PYTHONPATH，并提供 FastAPI TestClient。
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
from fastapi.testclient import TestClient

from api.main import app


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--print-io",
        action="store_true",
        default=False,
        help="打印支持该开关的用例的请求/响应 JSON（等价于设置环境变量 PYTEST_PRINT_IO=1）。",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--print-io", default=False):
        os.environ["PYTEST_PRINT_IO"] = "1"


@pytest.fixture
def api_client() -> TestClient:
    """内存中调用 ASGI，无需启动 uvicorn（类比不启 Tomcat 跑 Spring 测试）。"""
    return TestClient(app)
