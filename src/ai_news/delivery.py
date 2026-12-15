"""Delivery: email the rendered Digest over SMTP with TLS (stdlib only).

Host, port and credentials come from env / ``.env`` (``SMTP_HOST``, ``SMTP_PORT``,
``SMTP_USER``, ``SMTP_PASSWORD``); the sender is ``SMTP_USER`` (a Gmail address with an
app password). The one recipient comes from config ``[email] recipient``.
"""

from __future__ import annotations

import smtplib
import ssl
from collections.abc import Callable
from datetime import date
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from typing import Any, Protocol

from ai_news.config import Config

SMTP_SETTINGS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD")
TIMEOUT_SECONDS = 60


class DeliveryError(Exception):
    """The Digest could not be sent (missing settings or an SMTP failure)."""


class Mailer(Protocol):
    def send(self, *, to: str, subject: str, html: str) -> None:
        """Send one HTML email; raise on failure."""
        ...


def subject_for(day: date) -> str:
    return f"AI Digest — {day.isoformat()}"


class SmtpMailer:
    """SMTP over TLS: implicit TLS on port 465, STARTTLS on any other port.

    ``smtp`` and ``smtp_ssl`` default to ``smtplib.SMTP`` / ``smtplib.SMTP_SSL``; tests
    inject fakes.
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        *,
        smtp: Callable[..., Any] = smtplib.SMTP,
        smtp_ssl: Callable[..., Any] = smtplib.SMTP_SSL,
    ) -> None:
        self.host, self.port, self.user, self.password = host, port, user, password
        self._smtp, self._smtp_ssl = smtp, smtp_ssl

    def send(self, *, to: str, subject: str, html: str) -> None:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self.user
        message["To"] = to
        message["Date"] = formatdate(localtime=True)
        message["Message-ID"] = make_msgid()
        message.set_content("This Digest is HTML; open it in an HTML-capable mail client.")
        message.add_alternative(html, subtype="html")

        context = ssl.create_default_context()
        if self.port == 465:
            client = self._smtp_ssl(self.host, self.port, timeout=TIMEOUT_SECONDS, context=context)
        else:
            client = self._smtp(self.host, self.port, timeout=TIMEOUT_SECONDS)
        with client:
            if self.port != 465:
                client.starttls(context=context)
            client.login(self.user, self.password)
            client.send_message(message)


def create_mailer(config: Config) -> SmtpMailer:
    missing = [name for name in SMTP_SETTINGS if not config.secret(name)]
    if missing:
        raise DeliveryError(f"Missing SMTP settings in env / .env: {', '.join(missing)}")
    port = config.secret("SMTP_PORT") or ""
    try:
        port_number = int(port)
    except ValueError:
        raise DeliveryError(f"SMTP_PORT is not a number: {port!r}") from None
    return SmtpMailer(
        host=config.secret("SMTP_HOST") or "",
        port=port_number,
        user=config.secret("SMTP_USER") or "",
        password=config.secret("SMTP_PASSWORD") or "",
    )
