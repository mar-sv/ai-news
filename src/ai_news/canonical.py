"""Canonical URLs: Items with the same canonical URL always join the same Story."""

from __future__ import annotations

import logging
import re
from urllib.parse import parse_qsl, urlencode, urlsplit

log = logging.getLogger(__name__)

# Not "ref": on e.g. GitHub it selects a branch, so it can change the page.
TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "ref_src",
        "ref_url",
        "si",
        "trk",
        "_hsenc",
        "_hsmi",
        "__s",
    }
)
_ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org"}
_ARXIV_PATH = re.compile(r"^/(?:abs|pdf|html)/(.+?)(?:v\d+)?(?:\.pdf)?/?$")
_HF_PAPER_PATH = re.compile(r"^/papers/(\d{4}\.\d{4,5})(?:v\d+)?/?$")
_GITHUB_REPO = re.compile(r"^(/[^/]+/[^/]+)(.*)$")  # /<owner>/<repo>, then the rest


def canonicalize(url: str) -> str:
    """Normalize a URL so that trivially different links to the same page compare equal.

    Papers become ``arxiv:<id>`` whether linked via arXiv abs/pdf (any version) or
    Hugging Face papers. GitHub owner and repo names are lowercased (GitHub ignores their
    case; the rest of the path keeps it). Other URLs become ``https://host/path?query`` with the host
    lowercased, ``www.`` and tracking params stripped, no fragment, no trailing slash.
    A URL that cannot be parsed (bad port, broken IPv6 host) is returned stripped, as is.
    """
    url = url.strip()
    try:
        return _canonicalize(url)
    except ValueError:
        log.warning("Unparseable URL kept as is: %r", url)
        return url


def _canonicalize(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = parts.path

    if host in _ARXIV_HOSTS and (m := _ARXIV_PATH.match(path)):
        return f"arxiv:{m.group(1)}"
    if host == "huggingface.co" and (m := _HF_PAPER_PATH.match(path)):
        return f"arxiv:{m.group(1)}"
    if host == "github.com" and (m := _GITHUB_REPO.match(path)):
        path = m.group(1).lower() + m.group(2)

    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    )
    canonical = f"https://{host}{path.rstrip('/')}"
    if query:
        canonical += "?" + urlencode(query)
    return canonical
