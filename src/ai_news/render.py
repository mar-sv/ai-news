"""Render seam: Digest -> self-contained, Gmail-safe HTML (inline CSS only)."""

from __future__ import annotations

from html import escape
from urllib.parse import urlsplit

from ai_news.models import Digest, Footer, Item, Pick

FONT = "font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
MUTED = "color:#6b7280"
BADGE = (
    "display:inline-block;margin:0 0 6px;padding:2px 8px;border-radius:4px;background:#dc2626;"
    "color:#ffffff;font-size:11px;font-weight:700;letter-spacing:0.04em;text-transform:uppercase"
)
CARD = f"max-width:640px;background:#ffffff;border-radius:8px;{FONT};color:#111827"


def render(digest: Digest) -> str:
    sections = [
        _header(digest),
        _picks(digest.big_stories, digest.picks),
        _papers(digest.paper_picks),
        _footer(digest.footer),
    ]
    body = "\n".join(s for s in sections if s)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(_title(digest))}</title>
</head>
<body style="margin:0;padding:0;background:#f3f4f6">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f3f4f6">
<tr><td align="center" style="padding:16px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="{CARD}">
{body}
</table>
</td></tr>
</table>
</body>
</html>
"""


def _title(digest: Digest) -> str:
    return f"AI Digest — {digest.date.isoformat()}"


def _row(content: str, style: str = "") -> str:
    return f'<tr><td style="padding:12px 24px;{style}">{content}</td></tr>'


def _header(digest: Digest) -> str:
    return _row(
        f'<h1 style="margin:0;font-size:22px">{escape(_title(digest))}</h1>',
        "padding-top:24px;border-bottom:1px solid #e5e7eb",
    )


def _picks(big_stories: list[Pick], picks: list[Pick]) -> str:
    """Big Stories first, each with a badge, then the other Picks."""
    if not big_stories and not picks:
        return _row(f'<p style="margin:0;{MUTED}">No Picks today.</p>')
    return "\n".join([_pick(p, big=True) for p in big_stories] + [_pick(p) for p in picks])


def _papers(paper_picks: list[Pick]) -> str:
    """The Papers section; empty (omitted) when there are no Paper Picks."""
    if not paper_picks:
        return ""
    heading = _row(
        '<h2 style="margin:0;font-size:16px;text-transform:uppercase;letter-spacing:0.04em">Papers</h2>',
        "padding-top:20px;border-top:1px solid #e5e7eb",
    )
    return "\n".join([heading] + [_pick(p) for p in paper_picks])


def _pick(pick: Pick, big: bool = False) -> str:
    seed = pick.story.seed
    parts = [f'<span style="{BADGE}">Big Story</span><br>'] if big else []
    parts += [_link(seed.url, pick.headline, "font-size:17px;font-weight:600;color:#1d4ed8;text-decoration:none")]
    if pick.blurb:
        parts.append(f'<p style="margin:6px 0 0;font-size:15px;line-height:1.45">{escape(pick.blurb)}</p>')
    links = _item_links(pick)
    if links:
        parts.append(f'<p style="margin:6px 0 0;font-size:13px;{MUTED}">{links}</p>')
    return _row("".join(parts))


def _item_links(pick: Pick) -> str:
    """The other Items, plus the seed's discussion page if it has one."""
    seed = pick.story.seed
    shown = [i for i in pick.story.items if i is not seed]
    if seed.discussion_url:
        shown.insert(0, seed)
    return " &nbsp;|&nbsp; ".join(_item_link(i) for i in shown)


def _item_link(item: Item) -> str:
    label = item.source if item.engagement is None else f"{item.source} · {item.engagement}"
    href = item.discussion_url or item.url
    return _link(href, label, MUTED)


def _link(url: str, text: str, style: str) -> str:
    """A link to ``url``, or ``text`` alone (same style) unless the URL is http or https."""
    try:
        scheme = urlsplit(url.strip()).scheme.lower()
    except ValueError:
        scheme = ""
    if scheme not in ("http", "https"):
        return f'<span style="{style}">{escape(text)}</span>'
    return f'<a href="{escape(url)}" style="{style}">{escape(text)}</a>'


def _footer(footer: Footer) -> str:
    lines = [f"{footer.item_count} Items · {footer.story_count} Stories · {footer.candidate_count} Candidates"]
    if footer.failed_sources:
        lines.append("Failed Sources: " + ", ".join(footer.failed_sources))
    if footer.skipped_sources:
        lines.append("Skipped Sources: " + ", ".join(footer.skipped_sources))
    if footer.degraded_sources:
        lines.append("Partial Sources: " + ", ".join(footer.degraded_sources))
    lines.extend(footer.notes)
    content = "".join(f'<p style="margin:2px 0">{escape(line)}</p>' for line in lines)
    return _row(content, f"font-size:12px;{MUTED};border-top:1px solid #e5e7eb;padding-bottom:24px")
