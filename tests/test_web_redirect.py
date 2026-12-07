import unittest

try:
    from aiohttp.test_utils import AioHTTPTestCase
except ImportError:
    AioHTTPTestCase = None

if AioHTTPTestCase is not None:
    from services.web.__main__ import check_redirect
    from services.web.redirect import redirect_app, target

    class TargetTest(unittest.TestCase):

        def test_same_host_and_path_on_https(self):
            self.assertEqual(target("picrawler.local", "/log?label=cat", 443), "https://picrawler.local/log?label=cat")
            self.assertEqual(target("10.42.0.1:80", "/", 443), "https://10.42.0.1/")
            self.assertEqual(target("[fe80::1]:80", "/x", 8443), "https://[fe80::1]:8443/x")
            self.assertEqual(target("picrawler.local", "//evil.example/", 443), "https://picrawler.local//evil.example/")

        def test_malformed_hosts_are_not_echoed(self):
            for host in (None, "", "evil.example/path", "a b", "host:port", "user@evil.example", "x" * 300):
                self.assertIsNone(target(host, "/", 443), host)

        def test_needs_https(self):
            self.assertIsNone(check_redirect({}))
            self.assertEqual(check_redirect({"redirect_listen": "0.0.0.0:80", "cert": "c.pem"}), ("0.0.0.0", 80))
            with self.assertRaises(SystemExit):
                check_redirect({"redirect_listen": "0.0.0.0:80"})

    @unittest.skipIf(AioHTTPTestCase is None, "aiohttp not installed")
    class RedirectAppTest(AioHTTPTestCase):

        async def get_application(self):
            return redirect_app(443)

        async def test_every_request_is_redirected(self):
            for method, path in (("GET", "/"), ("GET", "/ca.crt"), ("POST", "/login"), ("GET", "/api/me?x=1")):
                resp = await self.client.request(method, path, headers={"Host": "picrawler.local"},
                                                 allow_redirects=False)
                self.assertEqual(resp.status, 308, path)
                self.assertEqual(resp.headers["Location"], "https://picrawler.local" + path)
                self.assertEqual(await resp.text(), "")

        async def test_bad_host(self):
            resp = await self.client.get("/", headers={"Host": "evil.example/x"}, allow_redirects=False)
            self.assertEqual(resp.status, 400)


if __name__ == "__main__":
    unittest.main()
