"""Heuristic URL and domain risk analysis.

Shared by the SMS engine (links found inside messages) and the QR engine
(links encoded in a scanned code). Dependency-free: no DNS or network calls
are made, so analysis is instant, private and works offline.
"""
from __future__ import annotations

import math
import re
from urllib.parse import urlparse, unquote

URL_RE = re.compile(
    r"""(?xi)
    \b(
        (?:https?://|www\.)
        [^\s<>"'\]\)]+
      |
        (?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+
        (?:com|net|org|in|co|io|xyz|top|info|online|site|club|icu|cf|tk|ga|ml|
           gq|buzz|link|live|shop|store|app|biz|ru|cn|me|ly|gd|at|to|pw|cc)
        (?:/[^\s<>"'\]\)]*)?
    )
    """
)

# URL shorteners hide the true destination - a strong phishing signal in SMS.
SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "rb.gy", "cutt.ly", "shorturl.at", "t.ly", "rebrand.ly", "bl.ink",
    "tiny.cc", "shorte.st", "adf.ly", "clck.ru", "vk.cc", "s.id", "qrco.de",
    "u.to", "v.gd", "x.co", "short.io", "1url.com", "trib.al",
}

# TLDs heavily abused by phishing kits and cheap throwaway registrations.
HIGH_RISK_TLDS = {
    "xyz", "top", "icu", "cf", "tk", "ga", "ml", "gq", "buzz", "club",
    "work", "click", "link", "rest", "fit", "surf", "cyou", "quest", "sbs",
    "cam", "bar", "country", "download", "review", "zip", "mov",
}
MEDIUM_RISK_TLDS = {"online", "site", "info", "biz", "pw", "cc", "space", "website", "store"}

# Brands impersonated in Indian payment phishing.
BRAND_TERMS = {
    "sbi": "State Bank of India", "onlinesbi": "State Bank of India",
    "hdfc": "HDFC Bank", "icici": "ICICI Bank", "axis": "Axis Bank",
    "kotak": "Kotak Bank", "pnb": "Punjab National Bank", "bob": "Bank of Baroda",
    "canara": "Canara Bank", "unionbank": "Union Bank", "yesbank": "Yes Bank",
    "idfc": "IDFC Bank", "indusind": "IndusInd Bank", "rbl": "RBL Bank",
    "paytm": "Paytm", "phonepe": "PhonePe", "gpay": "Google Pay",
    "googlepay": "Google Pay", "bhim": "BHIM", "npci": "NPCI", "upi": "UPI",
    "amazon": "Amazon", "flipkart": "Flipkart", "myntra": "Myntra",
    "jio": "Jio", "airtel": "Airtel", "irctc": "IRCTC", "aadhaar": "Aadhaar",
    "uidai": "UIDAI", "incometax": "Income Tax Department", "epfo": "EPFO",
    "netbanking": "net banking", "kyc": "KYC",
}

# Legitimate domains for those brands - used to spot look-alikes.
OFFICIAL_DOMAINS = {
    "onlinesbi.sbi", "sbi.co.in", "hdfcbank.com", "icicibank.com",
    "axisbank.com", "kotak.com", "pnbindia.in", "bankofbaroda.in",
    "canarabank.com", "unionbankofindia.co.in", "yesbank.in",
    "idfcfirstbank.com", "indusind.com", "rblbank.com",
    "paytm.com", "phonepe.com", "pay.google.com", "bhimupi.org.in",
    "npci.org.in", "amazon.in", "amazon.com", "flipkart.com", "myntra.com",
    "jio.com", "airtel.in", "irctc.co.in", "uidai.gov.in",
    "incometax.gov.in", "epfindia.gov.in",
}

CREDENTIAL_PATH_TERMS = {
    "login", "signin", "verify", "verification", "update", "kyc", "secure",
    "account", "netbanking", "auth", "confirm", "validate", "unlock",
    "reactivate", "suspend", "block", "refund", "claim", "reward", "otp",
    "pin", "password", "card", "cvv", "aadhaar", "pan", "wallet",
}

IP_HOST_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HEX_HOST_RE = re.compile(r"^0x[0-9a-f]+$", re.I)


def extract_urls(text):
    """Pull every URL-looking substring out of free text."""
    if not text:
        return []
    found, seen = [], set()
    for match in URL_RE.finditer(text):
        raw = match.group(1).rstrip(".,;:!?)\"'")
        key = raw.lower()
        if key not in seen:
            seen.add(key)
            found.append(raw)
    return found


def _shannon_entropy(s):
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalise(url):
    """Add a scheme when the text omitted it so urlparse behaves."""
    url = (url or "").strip()
    if not url:
        return ""
    if not re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I):
        if url.lower().startswith("upi:") or ":" in url.split("/")[0] and "//" not in url:
            return url
        return "http://" + url
    return url


def analyze_url(url):
    """Score a single URL from 0 (clean) to 100 (hostile).

    Returns a dict with the score, the registrable domain and a list of
    ``{code, weight, text}`` signals that the explainer turns into prose.
    """
    original = (url or "").strip()
    parsed = urlparse(normalise(original))
    host = (parsed.hostname or "").lower().strip(".")
    path = unquote(parsed.path or "")
    query = unquote(parsed.query or "")
    full = original.lower()

    signals = []
    score = 0

    def add(code, weight, text):
        nonlocal score
        score += weight
        signals.append({"code": code, "weight": weight, "text": text})

    if not host:
        return {"url": original, "host": "", "domain": "", "score": 0,
                "signals": [], "is_official": False}

    labels = host.split(".")
    tld = labels[-1] if len(labels) > 1 else ""
    domain = ".".join(labels[-2:]) if len(labels) >= 2 else host

    # registered/official domain short-circuit
    is_official = any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS)
    if is_official:
        return {"url": original, "host": host, "domain": domain, "score": 0,
                "signals": [{"code": "official_domain", "weight": 0,
                             "text": f"{host} is a recognised official domain."}],
                "is_official": True}

    # --- transport -----------------------------------------------------
    if parsed.scheme == "http":
        add("no_https", 10, "The link uses an unencrypted http:// connection.")

    # --- host shape ----------------------------------------------------
    if IP_HOST_RE.match(host) or HEX_HOST_RE.match(host):
        add("ip_host", 30, "The link points to a raw IP address instead of a website name.")

    if domain in SHORTENERS or host in SHORTENERS:
        add("shortener", 28, f"The link is hidden behind the URL shortener {host}.")

    if tld in HIGH_RISK_TLDS:
        add("risky_tld", 22, f"The domain ends in .{tld}, a suffix heavily used by scam sites.")
    elif tld in MEDIUM_RISK_TLDS:
        add("uncommon_tld", 10, f"The domain ends in .{tld}, which is uncommon for a real bank.")

    if len(labels) >= 5:
        add("deep_subdomains", 16,
            "The address is buried under many sub-domains to look like a real site.")

    if "xn--" in host:
        add("punycode", 26,
            "The address uses look-alike foreign characters to imitate a real name.")

    if "@" in original.split("//", 1)[-1].split("/")[0]:
        add("userinfo_trick", 30,
            "The link hides the real destination behind an '@' symbol.")

    if host.count("-") >= 3:
        add("many_hyphens", 12, "The domain name is padded with hyphens, a common scam pattern.")

    if len(host) > 40:
        add("long_host", 8, "The web address is unusually long.")

    # --- brand impersonation -------------------------------------------
    host_words = re.split(r"[.\-_]", host)
    for term, brand in BRAND_TERMS.items():
        if term in host_words or term in host.replace("-", "").replace(".", ""):
            if not is_official:
                add("brand_lookalike", 26,
                    f"The address imitates {brand} but is not its official website.")
                break

    # near-miss typosquat of an official domain
    for official in OFFICIAL_DOMAINS:
        core = official.split(".")[0]
        dom_core = domain.split(".")[0]
        if dom_core and core and dom_core != core:
            dist = _levenshtein(dom_core, core)
            if 0 < dist <= 2 and abs(len(dom_core) - len(core)) <= 2 and len(core) > 4:
                add("typosquat", 30,
                    f"The domain '{domain}' is a near-copy of the genuine '{official}'.")
                break

    # --- path & query ---------------------------------------------------
    combined = (path + " " + query).lower()
    hits = sorted({t for t in CREDENTIAL_PATH_TERMS if t in combined})
    if hits:
        weight = min(10 + 5 * len(hits), 24)
        add("credential_path", weight,
            "The page asks for sensitive actions ({}).".format(", ".join(hits[:4])))

    # lookahead (not `$`) because `combined` joins path and query with a space
    if re.search(r"\.(apk|exe|scr|jar|bat|msi|dll|apk\.\w+)(?=[\s?&#/]|$)", combined):
        add("executable", 34, "The link downloads an installable app file, not a web page.")

    token = re.sub(r"[^a-z0-9]", "", (path.split("/")[-1] or "").lower())
    if len(token) >= 10 and _shannon_entropy(token) > 3.2:
        add("random_token", 10, "The link ends in a random-looking tracking code.")

    if full.count("//") > 1:
        add("double_slash", 12, "The link contains a redirect to another website.")

    return {
        "url": original,
        "host": host,
        "domain": domain,
        "score": int(min(score, 100)),
        "signals": signals,
        "is_official": False,
    }


def analyze_text_links(text):
    """Analyse every URL inside a block of text; return the per-URL reports
    plus the worst score found."""
    reports = [analyze_url(u) for u in extract_urls(text)]
    worst = max((r["score"] for r in reports), default=0)
    return reports, worst
