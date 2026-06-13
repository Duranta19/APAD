"""Email sending over SMTP via fastapi-mail.

Configured for an SMTP server using an app password (e.g. Gmail: enable
2-Step Verification, then create an App Password at
https://myaccount.google.com/apppasswords and use it as MAIL_PASSWORD).

Env:
    MAIL_USERNAME   SMTP login (usually the full email address)
    MAIL_PASSWORD   app password imhq nfyj dypb wcyt
    MAIL_FROM       From address (defaults to MAIL_USERNAME)
    MAIL_SERVER     SMTP host   (default smtp.gmail.com)
    MAIL_PORT       SMTP port   (default 587, STARTTLS)
    MAIL_FROM_NAME  display name (default "A Paper A Day")
"""

import os
from functools import lru_cache

from fastapi_mail import ConnectionConfig, FastMail, MessageSchema, MessageType


@lru_cache(maxsize=1)
def _config() -> ConnectionConfig:
    username = os.getenv("MAIL_USERNAME", "")
    password = os.getenv("MAIL_PASSWORD", "")
    if not username or not password:
        raise RuntimeError(
            "MAIL_USERNAME / MAIL_PASSWORD are not set; add your SMTP login "
            "and app password to your .env file."
        )
    port = int(os.getenv("MAIL_PORT", "587"))
    return ConnectionConfig(
        MAIL_USERNAME=username,
        MAIL_PASSWORD=password,
        MAIL_FROM=os.getenv("MAIL_FROM", "") or username,
        MAIL_FROM_NAME=os.getenv("MAIL_FROM_NAME", "A Paper A Day"),
        MAIL_SERVER=os.getenv("MAIL_SERVER", "smtp.gmail.com"),
        MAIL_PORT=port,
        # Port 465 is implicit SSL; everything else (587) uses STARTTLS.
        MAIL_STARTTLS=port != 465,
        MAIL_SSL_TLS=port == 465,
        USE_CREDENTIALS=True,
        VALIDATE_CERTS=True,
    )


async def send_message(to: list[str], subject: str, html_body: str) -> None:
    """Send one HTML email to the given recipients."""
    if not to:
        raise ValueError("No recipients given for digest email")
    message = MessageSchema(
        subject=subject,
        recipients=to,
        body=html_body,
        subtype=MessageType.html,
    )
    await FastMail(_config()).send_message(message)
