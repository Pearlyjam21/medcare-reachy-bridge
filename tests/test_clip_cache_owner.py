"""Characterize both clip downloads and guard conditional-header ownership."""

import ast
import asyncio
import logging
from pathlib import Path

import httpx
import pytest

from medcare_reachy.bridge.app_client import AppClient


# Expectations read from the original two methods, before extracting the helper.
@pytest.mark.parametrize("kind", ["med", "line"])
@pytest.mark.parametrize("etag", [None, "", "old-key"])
@pytest.mark.parametrize("status,body,response_etag,expected", [
    (200, b"wav", '\"new-key\"', (b"wav", "new-key")),
    (200, b"wav", None, (b"wav", "")),
    (200, b"", '\"new-key\"', None),
    (304, b"", None, "unchanged"),
    (404, b"error", None, None),
    (500, b"error", None, None),
    (401, b"error", None, None),
    (302, b"", None, None),
    (204, b"", None, None),
    ("transport", b"", None, None),
    ("http-error", b"", None, None),
    ("unexpected", b"", None, None),
])
def test_clip_download_preserves_http_contract(kind, etag, status, body, response_etag, expected, caplog):
    caplog.set_level(logging.DEBUG, logger="medcare_reachy.bridge.app_client")
    seen = []
    unexpected = RuntimeError("unexpected transport bug")

    def handler(request):
        seen.append(request)
        if status == "transport":
            raise httpx.ConnectError("down", request=request)
        if status == "http-error":
            raise httpx.HTTPStatusError("bad", request=request, response=httpx.Response(500))
        if status == "unexpected":
            raise unexpected
        headers = {} if response_etag is None else {"ETag": response_etag}
        return httpx.Response(status, content=body, headers=headers)

    async def run():
        async with AppClient("http://app:8001", "rdv1.token", transport=httpx.MockTransport(handler)) as client:
            client.unreachable_since = 123.0
            try:
                if kind == "med":
                    return await client.med_clip("010", "02", "zh-TW", etag)
                return await client.line_clip("rest", "zh-TW", etag)
            finally:
                assert client.unreachable_since == 123.0

    if status == "unexpected":
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(run())
        assert caught.value is unexpected
    else:
        if kind == "line" and status == 404:
            expected = "missing"
        assert asyncio.run(run()) == expected
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert str(request.url).startswith("http://app:8001/api/device/clips/")
    assert request.url.path == ("/api/device/clips/med/10" if kind == "med" else "/api/device/clips/line/rest")
    assert dict(request.url.params) == ({"position": "2", "language": "zh-TW"} if kind == "med"
                                        else {"language": "zh-TW"})
    assert request.headers["Authorization"] == "Bearer rdv1.token"
    assert request.headers.get("If-None-Match") == (f'"{etag}"' if etag else None)
    assert request.extensions["timeout"] == dict(connect=40.0, read=40.0, write=40.0, pool=40.0)
    assert not [record for record in caplog.records if record.name == "medcare_reachy.bridge.app_client"]


def test_conditional_clip_header_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "app_client.py"
    occurrences = []
    for path in root.rglob("*.py"):
        if "tests" in path.relative_to(root).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        allowed = set()
        if path == owner:
            client = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AppClient")
            helper = next(node for node in client.body
                          if isinstance(node, ast.AsyncFunctionDef) and node.name == "_conditional_get")
            allowed = set(ast.walk(helper))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lower() == "if-none-match":
                assert node in allowed, f"Conditional clip header outside owner: {path.relative_to(root)}:{node.lineno}"
                occurrences.append(node)
    assert len(occurrences) == 1
