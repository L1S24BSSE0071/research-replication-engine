"""URL ingest (POST /papers/from-url): SSRF guards, PDF/HTML
pipelines, size cap, content-type and credential rejection.

No live network: DNS is a monkeypatched ``ingestion.resolve_hostname``
and HTTP is an httpx.MockTransport injected via
``ingestion._default_transport``. Because the fetcher pins connections
to the validated IP, the mock handler routes on the request path and
records the Host header / SNI extension it was given.

The session DB is shared with the other test files, so seeded papers
use unique markers.
"""
import fitz
import httpx
import pytest

from app.config import settings
from app.services import ingestion

MARKER = "ZqxUrlIngest"
PUBLIC_IP = "93.184.216.34"


def make_pdf(title, body):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=11)
    doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


class FakeNet:
    """Resolver + transport double recording every request."""

    def __init__(self, routes, dns=None):
        # routes: path -> httpx.Response or callable(request)->Response
        self.routes = routes
        self.dns = dns or {}
        self.requests = []
        self.resolved = []

    def resolver(self, hostname, port):
        self.resolved.append(hostname)
        return self.dns.get(hostname, [PUBLIC_IP])

    def handler(self, request):
        self.requests.append(request)
        route = self.routes.get(request.url.path)
        if route is None:
            return httpx.Response(404, content=b"not here")
        return route(request) if callable(route) else route


@pytest.fixture
def fake_net(monkeypatch):
    def install(routes, dns=None):
        net = FakeNet(routes, dns)
        monkeypatch.setattr(ingestion, "resolve_hostname", net.resolver)
        monkeypatch.setattr(
            ingestion, "_default_transport",
            lambda: httpx.MockTransport(net.handler))
        return net
    return install


def post_url(client, url, title=None):
    body = {"url": url}
    if title is not None:
        body["title"] = title
    return client.post("/papers/from-url", json=body)


# ------------------------------------------------------------ SSRF blocks
@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin",
    "http://127.1/admin",                # shorthand loopback literal
    "http://10.0.0.5/paper.pdf",
    "http://172.16.3.4/paper.pdf",
    "http://192.168.1.1/paper.pdf",
    "http://169.254.169.254/latest/meta-data/",
    "http://100.64.1.1/paper.pdf",       # CGNAT shared space
    "http://[::1]/admin",
    "http://[::ffff:127.0.0.1]/admin",   # IPv4-mapped loopback
    "http://[fe80::1]/admin",            # link-local
    "http://0.0.0.0/admin",
    "http://localhost:8000/papers",
    "http://api.localhost/papers",
    "file:///etc/passwd",
    "ftp://example.com/paper.pdf",
    "gopher://example.com/paper.pdf",
])
def test_ssrf_literal_and_scheme_blocks(client, fake_net, url):
    net = fake_net({})
    r = post_url(client, url)
    assert r.status_code == 422, r.text
    assert net.requests == []  # nothing was ever fetched


@pytest.mark.parametrize("addresses", [
    ["127.0.0.1"],                       # hostname resolving to loopback
    ["10.1.2.3"],
    ["192.168.0.9"],
    [PUBLIC_IP, "10.1.2.3"],             # one private answer poisons all
    ["::1"],
])
def test_ssrf_hostname_resolving_private_blocked(client, fake_net,
                                                 addresses):
    net = fake_net(
        {"/paper.pdf": httpx.Response(
            200, content=b"%PDF-fake",
            headers={"content-type": "application/pdf"})},
        dns={"papers.example.test": addresses})
    r = post_url(client, "https://papers.example.test/paper.pdf")
    assert r.status_code == 422, r.text
    assert net.resolved == ["papers.example.test"]
    assert net.requests == []


def test_ssrf_redirect_to_private_blocked(client, fake_net):
    net = fake_net(
        {"/start": httpx.Response(
            302, headers={"location": "http://169.254.169.254/latest/"})},
        dns={"example.com": [PUBLIC_IP]})
    r = post_url(client, "https://example.com/start")
    assert r.status_code == 422, r.text
    assert len(net.requests) == 1  # redirect target never fetched


def test_ssrf_redirect_to_hostname_resolving_private_blocked(
        client, fake_net):
    net = fake_net(
        {"/start": httpx.Response(
            302, headers={"location":
                          "https://internal.example.test/secret"})},
        dns={"example.com": [PUBLIC_IP],
             "internal.example.test": ["10.0.0.9"]})
    r = post_url(client, "https://example.com/start")
    assert r.status_code == 422, r.text
    assert len(net.requests) == 1


def test_redirect_to_credential_url_blocked(client, fake_net):
    net = fake_net({"/start": httpx.Response(
        302, headers={"location": "https://user:pass@example.com/x"})})
    r = post_url(client, "https://example.com/start")
    assert r.status_code == 422, r.text
    assert len(net.requests) == 1


def test_too_many_redirects_502(client, fake_net):
    net = fake_net({"/loop": httpx.Response(
        302, headers={"location": "/loop"})})
    r = post_url(client, "https://example.com/loop")
    assert r.status_code == 502, r.text
    # Initial request + 5 followed redirects; the 6th is refused.
    assert len(net.requests) == 6


@pytest.mark.parametrize("url", [
    "https://user:secret@example.com/paper.pdf",
    "https://user@example.com/paper.pdf",
    "http://:secret@example.com/paper.pdf",
])
def test_credential_url_rejected(client, fake_net, url):
    net = fake_net({})
    r = post_url(client, url)
    assert r.status_code == 422, r.text
    assert net.requests == []
    assert "credential" in r.json()["detail"]


# ------------------------------------------------------------ PDF ingest
def test_pdf_ingest_via_url(client, fake_net):
    title = f"{MARKER} Fetched PDF Study of Gadgets"
    pdf = make_pdf(title, f"{MARKER} fetched body about gadget scores "
                          f"reaching accuracy 0.91 on the bench set.")
    net = fake_net({"/papers/gadget.pdf": httpx.Response(
        200, content=pdf,
        # Magic bytes win over a generic declared type.
        headers={"content-type": "application/octet-stream"})})
    r = post_url(client, "https://example.com/papers/gadget.pdf")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["title"] == title
    assert body["source"] == "url"
    assert body["ingestion_method"] == "text"
    assert body["source_url"] == "https://example.com/papers/gadget.pdf"
    assert body["duplicate_warning"] is None
    assert body["claims"] == []
    # Connection pinned to the validated IP; Host/SNI keep the name.
    request = net.requests[0]
    assert request.url.host == PUBLIC_IP
    assert request.headers["host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"


def test_pdf_ingest_after_redirect_and_title_override(client, fake_net):
    pdf = make_pdf(f"{MARKER} Redirected Metadata Title",
                   f"{MARKER} redirected body text for the override "
                   f"check with enough words to extract cleanly.")
    fake_net({
        "/old": httpx.Response(301, headers={"location": "/new.pdf"}),
        "/new.pdf": httpx.Response(
            200, content=pdf,
            headers={"content-type": "application/pdf"}),
    })
    r = post_url(client, "https://example.com/old",
                 title=f"{MARKER} User Supplied Title")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["title"] == f"{MARKER} User Supplied Title"
    assert body["source_url"] == "https://example.com/new.pdf"


def test_arxiv_url_sets_arxiv_id(client, fake_net):
    pdf = make_pdf(f"{MARKER} Arxiv Linked Study",
                   f"{MARKER} arxiv linked body with method results "
                   f"and a dataset description for extraction.")
    fake_net({"/pdf/2401.01234": httpx.Response(
        200, content=pdf, headers={"content-type": "application/pdf"})},
        dns={"arxiv.org": [PUBLIC_IP]})
    r = post_url(client, "https://arxiv.org/pdf/2401.01234")
    assert r.status_code == 201, r.text
    assert r.json()["arxiv_id"] == "2401.01234"


def test_duplicate_warning_mirrors_upload(client, fake_net):
    pdf = make_pdf(f"{MARKER} Duplicate Fetch Study",
                   f"{MARKER} duplicate fetched body that will be "
                   f"ingested twice from the same URL path.")
    fake_net({"/dup.pdf": lambda request: httpx.Response(
        200, content=pdf, headers={"content-type": "application/pdf"})})
    first = post_url(client, "https://example.com/dup.pdf")
    assert first.status_code == 201, first.text
    assert first.json()["duplicate_warning"] is None
    second = post_url(client, "https://example.com/dup.pdf")
    assert second.status_code == 201, second.text
    warning = second.json()["duplicate_warning"]
    assert warning["existing_paper_id"] == first.json()["id"]
    assert warning["reason"] in ("same_content", "same_title")


# ------------------------------------------------------------ HTML ingest
def test_html_ingest_extracts_readable_text_and_title(client, fake_net):
    page = f"""<!DOCTYPE html>
<html><head><title>{MARKER} HTML Paper Title | Example Journal</title>
<meta property="og:title" content="{MARKER} HTML Paper Title">
<style>.x {{ color: red; }}</style>
<script>var secret = "script junk";</script></head>
<body>
<nav>Home Journals Login navigation junk</nav>
<main>
<h1>{MARKER} HTML Paper Title</h1>
<p>Abstract: {MARKER} html abstract describing a gadget method that
scores accuracy 0.88 on the public benchmark dataset split. The
method combines a lightweight feature extractor with a calibrated
classifier head, and it is evaluated against three baselines under
identical training budgets, data splits, and random seeds so that
the comparison isolates the contribution of the proposed component
rather than incidental differences in tuning or preprocessing.</p>
<p>Results confirm the approach generalises across seeds and the
reported values hold under repeated evaluation runs, with the
largest gains appearing on the hardest partition of the benchmark
and no measurable regression on the remaining partitions.</p>
</main>
<footer>Copyright footer junk</footer>
</body></html>"""
    fake_net({"/article": httpx.Response(
        200, content=page.encode(),
        headers={"content-type": "text/html; charset=utf-8"})})
    r = post_url(client, "https://example.com/article")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["title"] == f"{MARKER} HTML Paper Title"
    assert body["source"] == "url"
    assert body["ingestion_method"] == "html"
    assert body["content_type"] == "text/html"
    assert MARKER in body["abstract"]
    assert "script junk" not in body["abstract"]
    assert "navigation junk" not in body["abstract"]
    assert "footer junk" not in body["abstract"]


def test_html_without_readable_text_422(client, fake_net):
    fake_net({"/empty": httpx.Response(
        200, content=b"<html><head><title>x</title></head>"
                     b"<body><script>only()</script></body></html>",
        headers={"content-type": "text/html"})})
    r = post_url(client, "https://example.com/empty")
    assert r.status_code == 422, r.text
    assert "direct PDF link" in r.json()["detail"]


def html_response(page):
    return httpx.Response(
        200, content=page.encode(),
        headers={"content-type": "text/html; charset=utf-8"})


# A realistic abstract-length body, comfortably over the 500-char
# readable-text minimum for fetched HTML pages.
LONG_ABSTRACT = (
    "Abstract: this study evaluates a gadget classification method "
    "on a public benchmark dataset, comparing it against three "
    "baselines under identical training budgets, data splits, and "
    "random seeds. The method scores accuracy 0.88 on the held-out "
    "partition, and repeated evaluation across seeds confirms that "
    "the reported values hold without measurable regression on the "
    "remaining partitions of the benchmark. Ablations isolate the "
    "contribution of each component, and the error analysis shows "
    "the remaining failures concentrate on ambiguous examples that "
    "also mislead the strongest baseline, which suggests the "
    "approach is close to the practical ceiling for this dataset.")


def test_html_meta_refresh_interstitial_422(client, fake_net):
    # Live case shape: a "Transferring to the website..." hop with a
    # line of Persian and an immediate meta refresh. It must not
    # become a junk paper, and the target is not followed.
    marker = f"{MARKER}Interstitial"
    page = f"""<!DOCTYPE html>
<html><head><title>{marker} Transferring</title>
<meta http-equiv="refresh" content="0; url=/real-paper">
</head><body>
<p>Transferring to the website...</p>
<p>در حال انتقال به وب سایت، لطفا صبر کنید</p>
</body></html>"""
    net = fake_net({"/hop": html_response(page)})
    r = post_url(client, "https://example.com/hop")
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "redirect/interstitial" in detail
    assert "direct PDF link" in detail
    assert "upload the PDF" in detail
    assert len(net.requests) == 1  # refresh target never fetched
    assert client.get("/papers", params={"q": marker}).json() == []


def test_html_js_redirect_interstitial_422(client, fake_net):
    page = """<!DOCTYPE html>
<html><head><title>Please wait</title>
<script>window.location.href = "/real-paper";</script></head>
<body><p>Please wait while we redirect you to the article.</p>
</body></html>"""
    net = fake_net({"/js-hop": html_response(page)})
    r = post_url(client, "https://example.com/js-hop")
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "redirect/interstitial" in detail
    assert "direct PDF link" in detail
    assert len(net.requests) == 1


@pytest.mark.parametrize("script", [
    "location.replace('/real-paper');",
    "window.location = '/real-paper';",
    "document.location.assign('/real-paper');",
])
def test_js_redirect_target_detection(script):
    _title, _text, redirect = ingestion._extract_html(
        f"<html><head><script>{script}</script></head>"
        "<body><p>wait</p></body></html>".encode(),
        "text/html", final_url="https://example.com/hop")
    assert redirect["kind"] == "js"
    assert redirect["target"] == "/real-paper"


def test_html_tiny_page_without_redirect_422(client, fake_net):
    # A login wall: some readable text, no redirect signal, still
    # far too little to be a paper.
    page = """<!DOCTYPE html>
<html><head><title>Sign in</title></head>
<body><h1>Sign in to continue</h1>
<p>Access to this article requires an institutional login. Please
sign in with your university account to read the full text.</p>
</body></html>"""
    fake_net({"/login": html_response(page)})
    r = post_url(client, "https://example.com/login")
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "readable text" in detail
    assert str(ingestion.MIN_HTML_READABLE_CHARS) in detail
    assert "interstitial, or login" in detail
    assert "direct PDF link" in detail


def test_html_immediate_meta_refresh_rejected_despite_long_text(
        client, fake_net):
    # Boilerplate padding does not rescue an immediate meta-refresh
    # hop: a browser would never show this page.
    page = f"""<!DOCTYPE html>
<html><head><title>Consent</title>
<meta http-equiv="refresh" content="0; url=/real-paper"></head>
<body><p>{LONG_ABSTRACT}</p></body></html>"""
    fake_net({"/consent": html_response(page)})
    r = post_url(client, "https://example.com/consent")
    assert r.status_code == 422, r.text
    assert "meta refresh" in r.json()["detail"]


def test_html_landing_page_with_abstract_passes_despite_incidental(
        client, fake_net):
    # A real landing page: abstract over the minimum, a slow
    # session-refresh meta tag, and a conditional script redirect.
    # None of that makes it an interstitial.
    page = f"""<!DOCTYPE html>
<html><head><title>{MARKER} Landing Page Study</title>
<meta property="og:title" content="{MARKER} Landing Page Study">
<meta http-equiv="refresh" content="300; url=/session-refresh">
<script>if (window.innerWidth < 600) {{
  window.location.href = "/mobile/landing";
}}</script></head>
<body><main><h1>{MARKER} Landing Page Study</h1>
<p>{LONG_ABSTRACT}</p></main></body></html>"""
    fake_net({"/landing": html_response(page)})
    r = post_url(client, "https://example.com/landing")
    assert r.status_code == 201, r.text
    assert r.json()["ingestion_method"] == "html"
    assert r.json()["title"] == f"{MARKER} Landing Page Study"


@pytest.mark.parametrize("chars,expected", [(499, 422), (500, 201)])
def test_html_readable_text_minimum_boundary(client, fake_net,
                                             chars, expected):
    assert ingestion.MIN_HTML_READABLE_CHARS == 500
    text = ("abcdef " * 100)[:chars]
    assert len(text) == chars
    page = (f"<html><head><title>{MARKER} Boundary Study {chars}"
            f"</title></head><body><p>{text}</p></body></html>")
    fake_net({f"/boundary-{chars}": html_response(page)})
    r = post_url(client, f"https://example.com/boundary-{chars}")
    assert r.status_code == expected, r.text


# ------------------------------------------------------------ rejections
@pytest.mark.parametrize("content_type,body", [
    ("image/png", b"\x89PNG\r\n\x1a\nnot a paper"),
    ("text/plain", b"plain text is not ingested from a URL"),
    ("application/zip", b"PK\x03\x04zip bytes"),
    ("application/pdf", b"declared pdf but no magic header here"),
    ("", b"mystery bytes with no declared type at all"),
])
def test_bad_content_type_422(client, fake_net, content_type, body):
    headers = {"content-type": content_type} if content_type else {}
    fake_net({"/file": httpx.Response(200, content=body,
                                      headers=headers)})
    r = post_url(client, "https://example.com/file")
    assert r.status_code == 422, r.text


def test_oversize_response_413(client, fake_net, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0.0005)  # ~512 B cap
    pdf = make_pdf(f"{MARKER} Oversize Study",
                   f"{MARKER} oversize body " + "padding words " * 200)
    assert len(pdf) > 512
    fake_net({"/big.pdf": httpx.Response(
        200, content=pdf, headers={"content-type": "application/pdf"})})
    r = post_url(client, "https://example.com/big.pdf")
    assert r.status_code == 413, r.text


def test_oversize_streaming_aborts_without_content_length(
        client, fake_net, monkeypatch):
    # Chunked body with no Content-Length: the streaming cap decides.
    monkeypatch.setattr(settings, "max_upload_mb", 0.0005)
    def chunks():
        yield b"%PDF-1.4 "
        for _ in range(50):
            yield b"x" * 1024
    fake_net({"/stream.pdf": lambda request: httpx.Response(
        200, content=chunks(),
        headers={"content-type": "application/pdf"})})
    r = post_url(client, "https://example.com/stream.pdf")
    assert r.status_code == 413, r.text


def test_upstream_http_error_502(client, fake_net):
    fake_net({"/gone": httpx.Response(404, content=b"nope")})
    r = post_url(client, "https://example.com/gone")
    assert r.status_code == 502, r.text
    assert "404" in r.json()["detail"]


def test_dns_failure_502(client, fake_net, monkeypatch):
    def boom(hostname, port):
        raise ingestion.UrlFetchError("Could not resolve URL host.")
    monkeypatch.setattr(ingestion, "resolve_hostname", boom)
    r = post_url(client, "https://missing.example.test/paper.pdf")
    assert r.status_code == 502, r.text


@pytest.mark.parametrize("body", [{}, {"url": ""}, {"url": "   "},
                                  {"url": "not a url"},
                                  {"url": "example.com/paper.pdf"}])
def test_malformed_body_422(client, fake_net, body):
    fake_net({})
    r = client.post("/papers/from-url", json=body)
    assert r.status_code == 422, r.text


# ------------------------------------------------------------ unit level
def test_fetch_url_bytes_injectable_resolver_and_transport():
    seen = {}

    def handler(request):
        seen["host"] = request.url.host
        seen["host_header"] = request.headers["host"]
        return httpx.Response(
            200, content=b"<html><body>hi</body></html>",
            headers={"content-type": "text/html"})

    fetched = ingestion.fetch_url_bytes(
        "http://papers.example.test:8080/a?x=1",
        max_bytes=1024,
        resolver=lambda host, port: ["8.8.8.8"],
        transport=httpx.MockTransport(handler))
    assert fetched["final_url"] == \
        "http://papers.example.test:8080/a?x=1"
    assert seen == {"host": "8.8.8.8",
                    "host_header": "papers.example.test:8080"}


def test_fetch_url_bytes_size_cap_is_exact():
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, content=b"x" * 2048,
        headers={"content-type": "text/html"}))
    with pytest.raises(ingestion.UrlFetchError) as excinfo:
        ingestion.fetch_url_bytes(
            "https://example.com/big", max_bytes=1024,
            resolver=lambda host, port: [PUBLIC_IP],
            transport=transport)
    assert excinfo.value.status_code == 413
