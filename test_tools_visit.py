import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx

with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test"}):
    import tools_visit


class VisitBackendTests(unittest.IsolatedAsyncioTestCase):
    def mock_http(self, handler):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.enterContext(patch("tools_visit.httpx.AsyncClient", return_value=client))

    async def test_monid_visits_multiple_pages_without_jina_keys(self):
        urls = ["https://example.org/中文", "https://example.org/second"]
        seen = []

        def respond(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://api.monid.ai/v1/run")
            self.assertEqual(request.headers["Authorization"], "Bearer fake-monid-key")
            self.assertEqual(request.headers["Content-Type"], "application/json; charset=utf-8")
            payload = json.loads(request.content)
            url, = payload["input"]["body"]["urls"]
            self.assertIn(url, urls)
            self.assertIn(url.encode("utf-8"), request.content)
            self.assertEqual(payload, {
                "provider": "tinyfish",
                "endpoint": "/free/fetch",
                "input": {"body": {"urls": [url], "format": "markdown", "ttl": 0}},
            })
            seen.append(url)
            return httpx.Response(200, json={
                "status": "COMPLETED",
                "output": {"results": [{"text": f"  Markdown for {url}  "}]},
            })

        async def summarize(text, goal):
            return tools_visit.ExtractionResult(evidence=text, parsed=True)

        # Each concurrent visit opens its own client.
        transport = httpx.MockTransport(respond)
        client_class = httpx.AsyncClient

        def make_client(**kwargs):
            return client_class(transport=transport, **kwargs)

        with (
            patch.dict(os.environ, {"MONID_API_KEY": "fake-monid-key"}),
            patch.object(tools_visit, "JINA_API_KEYS", []),
            patch.object(tools_visit, "JINA_ENABLED", False),
            patch("tools_visit.httpx.AsyncClient", side_effect=make_client),
            patch("tools_visit.summarize_content_result", side_effect=summarize),
            patch("tools_visit.fetch_page", new_callable=AsyncMock) as direct,
        ):
            result = await tools_visit.visit_pages_result(urls, "test goal")

        self.assertCountEqual(seen, urls)
        self.assertTrue(result.success)
        self.assertEqual(
            [item.text for item in result.evidence_items],
            [f"Markdown for {url}" for url in urls],
        )
        direct.assert_not_awaited()

    async def test_monid_provider_error_uses_existing_direct_fallback(self):
        url = "https://example.org/missing"

        def respond(request):
            return httpx.Response(200, json={
                "status": "COMPLETED",
                "providerResponse": {"httpStatus": 404, "error": {"message": "Not found"}},
            })

        self.mock_http(respond)
        direct_error = f"[visit] HTTP 404 error for {url}"
        with (
            patch.dict(os.environ, {"MONID_API_KEY": "fake-monid-key"}),
            patch("tools_visit.fetch_page", new_callable=AsyncMock, return_value=direct_error) as direct,
        ):
            result = await tools_visit.visit_page_result(url, "test goal")

        direct.assert_awaited_once_with(url)
        self.assertFalse(result.success)
        self.assertIn(direct_error, result.content)
        self.assertIn("The webpage content could not be accessed.", result.content)

    async def test_unset_monid_key_keeps_jina_reader_request(self):
        url = "https://example.org/page"

        def respond(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url), f"https://r.jina.ai/{url}")
            self.assertEqual(request.headers["Authorization"], "Bearer fake-jina-key")
            return httpx.Response(200, text="  Jina Reader Markdown  ")

        self.mock_http(respond)
        with patch.dict(os.environ), patch.object(tools_visit, "JINA_API_KEYS", ["fake-jina-key"]):
            os.environ.pop("MONID_API_KEY", None)
            text = await tools_visit.fetch_page_jina(url)

        self.assertEqual(text, "Jina Reader Markdown")
