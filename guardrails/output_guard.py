"""Output guardrails: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOW = {"zomato.com"}          # subdomains such as support.zomato.com are also allowed

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                      # sixteen digits
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{5}[ -]?\d{5}(?!\d)")         # ten-digit mobile numbers
LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+")


def _allowed(url):
    host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOW)


def mask_output(text):
    """Return (clean_text, list_of_actions)."""
    actions = []

    def link_sub(m):
        raw = m.group(0)
        url = raw.rstrip(".,;:!?")
        tail = raw[len(url):]
        if _allowed(url):
            return raw
        actions.append("link removed")
        return "[link removed]" + tail

    text = LINK.sub(link_sub, text)
    for name, pat, repl in [("email masked", EMAIL, "[email masked]"),
                            ("card number masked", CARD, "[card masked]"),
                            ("phone number masked", PHONE, "[phone masked]")]:
        text, n = pat.subn(repl, text)
        actions += [name] * n
    return text, actions