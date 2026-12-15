# SPDX-License-Identifier: Apache-2.0
"""Local HTTP regression tests for early POST rejections."""

import http.client
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

from memory_kernel import AnchorLedger
from planz_api import ApiConfig, MemoryService, PlanzApiError, PlanzClient, create_server
from planz_api.service import ForgetRegistry


class EarlyResponseTest(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(delete=False) as file:
            path = Path(file.name)
        self.addCleanup(path.unlink, missing_ok=True)
        config = ApiConfig(token="fixture", max_body_bytes=1024)
        service = MemoryService(AnchorLedger(None, b"local-test-key-16"), config=config,
                                registry=ForgetRegistry(path))
        self.server = create_server(config, service=service, port=0)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def test_sdk_receives_complete_denial_on_all_post_routes(self):
        for token in (None, "wrong"):
            client = PlanzClient(self.base, token=token, timeout=3)
            for i in range(20):
                for call, kwargs in ((client.search, {"query": "雨伞"}),
                                     (client.answer, {"segments": []}),
                                     (client.forget, {"l0_id": "a_000000",
                                                      "emitted_at": "2026-12-15T00:00:00Z"})):
                    with self.subTest(attempt=i, route=call.__name__, has_token=bool(token)):
                        with self.assertRaises(PlanzApiError) as caught:
                            call(**kwargs)
                        err = caught.exception
                        self.assertEqual((err.status, err.error_type), (401, "unauthorized"))
                        self.assertEqual(err.payload, {"error": {"type": "unauthorized",
                                                              "message": "missing or invalid token"}})

    def test_auth_precedes_body_processing_even_when_body_never_arrives(self):
        with patch.object(self.server.RequestHandlerClass, "_read_json",
                          side_effect=AssertionError("unauthorized body parsed")) as read_json:
            for length, body in (("12", b""), ("9999999999", b""), ("bad", b""),
                                 ("2", b"\xff\xff"), ("32768", b"x" * 32768)):
                with self.subTest(length=length), socket.create_connection(
                        self.server.server_address, timeout=3) as conn:
                    # Keep the write side open. Waiting for Content-Length or EOF would hang.
                    conn.sendall(b"POST /v1/memory/search HTTP/1.1\r\nHost: localhost\r\n"
                                 b"Content-Length: " + length.encode() + b"\r\n\r\n" + body)
                    with http.client.HTTPResponse(conn) as response:
                        response.begin()
                        self.assertEqual(response.status, 401)
                        self.assertEqual(response.getheader("Connection"), "close")
                        self.assertEqual(json.loads(response.read())["error"]["type"], "unauthorized")
            read_json.assert_not_called()

    def test_authenticated_oversize_and_early_routing_errors_keep_status(self):
        for path, status in (("/v1/memory/search", 413), ("/health", 405), ("/unknown", 404)):
            with self.subTest(path=path):
                conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
                try:
                    conn.request("POST", path, b"x" * 32768,
                                 {"Authorization": "Bearer fixture"})
                    with conn.getresponse() as response:
                        self.assertEqual(response.status, status)
                        self.assertIn("error", json.loads(response.read()))
                finally:
                    conn.close()
