"""PII detection and redaction.

Two directions, both necessary:

* **Inbound** — the question goes to a model provider, into the audit log and into
  the answer cache. It is cleaned before any of them sees it.
* **Outbound** — the answer, with its citations and passages, is made of what the
  corpus holds, which is where most of the personal data is.

The passages go into the prompt as they are stored. To keep personal data from the
model provider, take it out before you index.

Regex detection with validation where the format allows it: a 16-digit string is
only a card number if it passes Luhn, and checking costs nothing. Validation is
what keeps the false-positive rate low enough to run redaction by default.

What this does not do
---------------------
There is no NER-backed detector and no provider switch. :class:`PIIRedactor`
takes ``settings`` and nothing else, and the entity list it walks is
``security.pii_entities`` against the regex table below. The docstring here used
to tell operators to "install Presidio and set ``provider='presidio'``" — a
parameter that has never existed, in a module whose whole job is to be trusted.

The limits that follow are the regex engine's, not a configuration choice:
detection is format-driven, so an entity with no distinguishing shape — a person's
name, a street address, a free-text account reference — is not found at all.
Treat this as a net for the formats it names, not as a guarantee that redacted
text is clean. A deployment needing NER should run the text through its own
detector before handing it to this library.
"""

from __future__ import annotations

import hmac
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from ipaddress import IPv4Address
from pathlib import PurePath
from typing import Any, TypeVar

import structlog

from ragorc.core.errors import ConfigError
from ragorc.core.settings import SecuritySettings, get_settings

log = structlog.get_logger(__name__)

__all__ = ["PIIFinding", "PIIRedactor"]

_T = TypeVar("_T")

# The pieces of PRIVATE_KEY. A quoted key is seldom the file it came from: it gets
# indented, escaped or put on one line, so `_GAP` is what may stand between its lines.
_GAP = r"""(?:\\[nrt]|[\s"'`>|\\,.*#])"""
_BREAK = rf"(?>{_GAP}*?(?:\\[nr]|[\r\n]){_GAP}*+)"
_BASE64 = r"[A-Za-z0-9+/=]"
_LONG_LINE = rf"(?:{_GAP}*+{_BASE64}{{40,}}+)"
_SHORT_LINE = rf"(?:{_GAP}*+{_BASE64}++)"
_KIND = r"(?:[A-Z0-9]{1,10} ){0,2}PRIVATE KEY(?: BLOCK)?-----"
_KEY_HEADERS = (
    rf"(?:{_GAP}*+(?:Proc-Type|DEK-Info|Version|Comment|Charset|Hash|MessageID):"
    rf"(?:(?!\s?{_BASE64}{{40}})[^\r\n\\])*+)*+"
)

_DETECTORS: dict[str, re.Pattern[str]] = {
    # At most 64 characters before the `@`, as RFC 5321 has it: where a URL or a text
    # without spaces runs into an address, nothing else shows where that begins.
    "EMAIL": re.compile(r"\b[\w.!#$%&'*+/=?^`{|}~-]{1,64}+@[\w-]+(?:\.[\w-]+)+\b"),
    # Deliberately conservative: requires a separator or country code so it does
    # not match every 10-digit identifier in a corpus.
    "PHONE": re.compile(
        r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?!\d)"
    ),
    "CREDIT_CARD": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
    "SSN": re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    "IP": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "AWS_KEY": re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b"),
    # The first line always, and the key with it when there is one: text about keys also
    # names that line. A key is base64 line by line up to the last line, or long lines of
    # it however they are joined, whose last line a cut-off answer may lack.
    "PRIVATE_KEY": re.compile(
        rf"-----BEGIN {_KIND}(?:{_KEY_HEADERS}(?:"
        rf"(?:{_BREAK}{_BASE64}++)*+{_BREAK}-----END {_KIND}"
        rf"|{_LONG_LINE}++(?:{_SHORT_LINE}{{0,2}}+{_GAP}*+-----END {_KIND}"
        rf"|{_SHORT_LINE}?+{_GAP}*+\Z|{_BREAK}{_BASE64}++(?={_BREAK}|\Z))?+"
        r"))?+"
    ),
    "JWT": re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}\b"),
    "PASSPORT": re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"),
}

#: The country codes in use, without those of the two plans whose numbers all have 11 digits.
_COUNTRY = (
    r"(?:2(?:0|1[12368]|[234]\d|5[0-8]|6\d|7|9[01789])|3(?:[0-469]|5\d|7[0-8]|8[0-35-79])"
    r"|4(?:[013-9]|2[013])|5(?:[1-8]|[09]\d)|6(?:[0-6]|7[02-9]|8[0-35-9]|9[0-2])"
    r"|8(?:[1246]|0[08]|5[02356]|7[08]|8[0-368])|9(?:[0-58]|6[0-8]|7[0-79]|9[2-68]))"
)

#: What the patterns above miss. For a card or a phone number these are the forms that show
#: by themselves where the value begins and ends: those above also take in the digits next
#: to it, and the longer number then fails its check: a card with `123` behind it, or one
#: phone number under another.
_SECOND: dict[str, re.Pattern[str]] = {
    # No word begins in the 64 characters before the `@`: they are the middle of one.
    "EMAIL": re.compile(r"@(?<=(?P<value>\w{64})@)[\w-]+(?:\.[\w-]+)+\b"),
    # A look-ahead, so that a number which fails its checksum does not use up a card that
    # begins inside it. More than one group of four on either side is a row of numbers,
    # and in a long enough row some four groups always pass.
    "CREDIT_CARD": re.compile(
        r"""(?=[2-6])(?<!\d)(?<!\d{4}[ -]\d{4}[ -])(?=(?P<value>
              (?:4\d{3}|5[1-5]\d\d|2[2-7]\d\d|6\d{3}|35\d\d)([ -]?)\d{4}\2\d{4}\2\d{4}
                (?!(?:[ -]\d{4}){2})
            | 3[47]\d\d([ -]?)\d{6}\3\d{5}
            | 3(?:0[0-5]|[689]\d)\d([ -]?)\d{6}\4\d{4}
            )(?!\d))""",
        re.VERBOSE,
    ),
    "PHONE": re.compile(
        rf"""(?=[+(\d])(?:
              # +14155552671, +44 20 7946 0958. Not +1000000000 or +268435456, nor the
              # plus of a sum or of a version: x+14155552671, 1.0+20130313144700. Digits
              # in one run may as well be a count, unless they begin as a number does:
              # +4294967296 would be in a country 429, and +1234567890 is one digit short.
              (?<![A-Za-z\d])\+(?!\d*0{{6}}|\d{{9}}(?!\d))
                (?!(?!(?:1[2-9]\d\d[2-9]\d{{6}}|7\d{{10}}|{_COUNTRY}\d+)(?!\d))\d{{10}})
                [1-9]\d{{0,2}}[ .-]?(?:\(\d{{2,4}}\)|\d{{2,4}})[ .-]?\d{{3,4}}[ .-]?\d{{3,4}}
              # +33 1 42 68 53 00, +84 91 234 56 78
            | (?<![A-Za-z\d])\+(?=(?:[ .-]?\d){{9}})(?:7|{_COUNTRY})[ .-]
                \d{{1,4}}(?:[ .-]\d{{3}})?(?:[ .-]\d\d){{2,4}}
              # (415) 555-2671
            | \(\d{{2,4}}\)[ .-]?\d{{3,4}}[ .-]?\d{{3,4}}
              # 415-555-2671, 1.415.555.2671, 03-1234-5678
            | (?<!\d)(?<!\d[.-])
              (?:(?:1[.-])?\d{{3}}([.-])\d{{3}}\1\d{{4}}|0[1-9]\d{{0,2}}([.-])\d{{3,4}}\2\d{{3,4}})
              (?![.-]\d)
              # 0912 345 678. Not a row of times: 0930 1015 1130.
            | (?<!\d)(?<!\d[ ])(?!\d{{4}}[ ]\d{{4}}[ ]\d{{4}})
              0[1-9]\d{{1,2}}[ ]\d{{3,4}}[ ]\d{{3,4}}(?![ ]\d)
            )(?!\d)""",
        re.VERBOSE,
    ),
}

#: A key that is still arriving: everything up to the end could belong to it.
_OPEN_KEY = re.compile(
    rf"-----BEGIN {_KIND}{_KEY_HEADERS}(?:(?:{_BREAK}{_BASE64}++)*+"
    rf"|{_LONG_LINE}*+{_SHORT_LINE}{{0,2}}+){_GAP}*+(?:-[-\w ]{{0,60}}+)?+\Z"
)

#: A time or an id as `isoformat()` and `str(uuid)` write them, whose digits pass for a phone
#: or a card number. Only a value that is nothing else: within a text they could be one.
_TIME_OR_ID = re.compile(
    r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|[+-]\d\d:?\d\d)?"
    r"|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
)

#: What a caller looks a document, a passage, a tenant or a request up by.
_ID_NAMES = frozenset(
    {
        *("chunk_id", "chunk_ids", "source_chunk_ids", "parent_id", "children_ids"),
        *("document_id", "document_ids", "source_document_ids", "tenant_id", "request_id"),
    }
)

#: Detectors whose format carries a checksum, so a match can be confirmed.
_VALIDATORS = {"CREDIT_CARD": "luhn", "IBAN": "iban_mod97"}


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _iban_mod97(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if len(compact) < 15:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    try:
        return int(numeric) % 97 == 1
    except ValueError:
        return False


def _plausible_phone(text: str, match: re.Match[str]) -> bool:
    """Reject phone matches that are slices of a longer numeric sequence."""
    digits = re.sub(r"\D", "", match.group(0))
    if not 7 <= len(digits) <= 15:  # ITU E.164 range
        return False
    tail = text[match.end() : match.end() + 6]
    if re.match(r"^[\s.-]?\d{3,}", tail):
        return False
    head = text[max(0, match.start() - 6) : match.start()]
    return not re.search(r"\d{3,}[\s.-]?$", head)


@dataclass(slots=True)
class PIIFinding:
    entity: str
    value: str
    start: int
    end: int
    confidence: float = 1.0


def _confirm(entity: str, text: str, match: re.Match[str]) -> PIIFinding | None:
    """What a match amounts to, or ``None`` when it fails the check for its format."""
    start, end = match.span()
    if "value" in match.re.groupindex:
        # What a look-around saw of the value is in this group, not in the match.
        start, end = min(start, match.start("value")), max(end, match.end("value"))
    raw = text[start:end]
    confidence = 1.0
    validator = _VALIDATORS.get(entity)
    if validator == "luhn":
        digits = re.sub(r"[ -]", "", raw)
        if not (13 <= len(digits) <= 19 and _luhn(digits)):
            return None
    elif validator == "iban_mod97":
        if not _iban_mod97(raw):
            return None
    elif entity == "PHONE":
        # No checksum exists for phone numbers, so reject the two
        # shapes that produce most false positives: a match that is
        # really a slice of a longer digit run (an account number,
        # an unvalidated card), and one with implausible length.
        if match.re is not _SECOND["PHONE"] and not _plausible_phone(text, match):
            return None
        confidence = 0.6
    elif entity in ("PASSPORT", "IP"):
        # Formats with no checksum: report, but flag the uncertainty
        # so a caller can choose to only act on high-confidence hits.
        confidence = 0.6
    return PIIFinding(entity, raw, start, end, confidence)


def disjoint(text: str, findings: Iterable[PIIFinding]) -> list[PIIFinding]:
    """The findings in order, without overlaps and without giving up a character.

    Of two matches where one lies inside the other (a card number inside a phone pattern)
    the longer is kept, as the more specific detection. Where they only overlap, the later
    one is cut back to what the first leaves. It used to be dropped, and
    `+1 415-555-2671jane@acme.com` kept its `jane@acme.com`.
    """
    kept: list[PIIFinding] = []
    for f in sorted(findings, key=lambda f: (f.start, -f.end)):
        start = f.start
        if kept and start < kept[-1].end:
            if f.end <= kept[-1].end:
                continue
            start = kept.pop().start if f.entity == kept[-1].entity else kept[-1].end
        kept.append(PIIFinding(f.entity, text[start : f.end], start, f.end, f.confidence))
    return kept


def _hash_key(settings: SecuritySettings) -> bytes:
    """``pii_hash_secret``, refused when it is missing or short enough to guess.

    Not with a ``ValueError``: from a validator, pydantic repeats the secret in its message.
    """
    secret = settings.pii_hash_secret.get_secret_value()
    if len(secret) < 32:
        raise ConfigError(
            "hashing PII needs a security.pii_hash_secret of at least 32 characters",
            hint="set RAGORC_SECURITY__PII_HASH_SECRET to the output of `openssl rand -hex 32`",
        )
    return secret.encode()


@dataclass(slots=True)
class PIIResult:
    text: str
    findings: list[PIIFinding] = field(default_factory=list)
    flagged: bool = False
    """The findings are still in ``text``: the action was ``flag``."""

    @property
    def found(self) -> bool:
        return bool(self.findings)

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.entity for f in self.findings))


class PIIRedactor:
    """Finds and rewrites personal data."""

    def __init__(self, settings: SecuritySettings | None = None) -> None:
        self.settings = settings or get_settings().security
        self.entities = [e.upper() for e in self.settings.pii_entities]
        self._patterns = [
            (entity, pattern)
            for entity in self.entities
            for pattern in (_DETECTORS[entity], _SECOND.get(entity))
            if pattern is not None
        ]

    def detect(self, text: str) -> list[PIIFinding]:
        return disjoint(text, [finding for _, finding in self.scan(text) if finding])

    def scan(
        self, text: str, start: int = 0, resume: Mapping[re.Pattern[str], int] | None = None
    ) -> Iterator[tuple[re.Match[str], PIIFinding | None]]:
        """Every match from ``start`` on, with the finding it amounts to, if any.

        A match that fails its check matters too. It uses up the text it spans, so where a
        pattern looks next, and what it finds there, depends on it. A stream scans an
        answer in parts and gives back in ``resume`` how far each pattern had got.
        """
        resume = resume or {}
        for entity, pattern in self._patterns:
            for match in pattern.finditer(text, resume.get(pattern, start)):
                yield match, _confirm(entity, text, match)

    def open_key(self, text: str) -> int:
        """Where a private key that ``text`` breaks off in begins, or its length."""
        key = _OPEN_KEY.search(text) if "PRIVATE_KEY" in self.entities else None
        return key.start() if key else len(text)

    def redact(self, text: str, *, action: str | None = None) -> PIIResult:
        """Rewrite detected PII. ``hash`` keeps values joinable across records
        (the same email always maps to the same token) without exposing them, as long as
        ``security.pii_hash_secret`` stays one — useful when the corpus needs entity
        consistency after redaction."""
        if not self.settings.enable_pii_redaction or not text:
            return PIIResult(text=text)
        return self.rewrite(text, self.detect(text), action=action)

    def redact_nested(self, value: _T) -> tuple[_T, tuple[str, ...]]:
        """:meth:`redact` for every text inside ``value``, with the kinds that were found.

        Goes into dataclasses, mappings with their keys, and sequences. Ids stay. Whatever
        changes is a copy: passages belong to whoever retrieved them, and an index in
        memory hands out its own.
        """
        if not self.settings.enable_pii_redaction:
            return value, ()
        kinds: dict[str, None] = {}

        def clean(value: Any) -> Any:
            if isinstance(value, str):
                if _TIME_OR_ID.fullmatch(value):
                    return value
                result = self.redact(value)
                kinds.update(dict.fromkeys(result.entities))
                return result.text
            if isinstance(value, (PurePath, IPv4Address)):  # the JSON of an answer has their text
                text = str(value)
                return value if (new := clean(text)) is text else new
            if isinstance(value, Mapping):
                # A passage as a cache keeps it. In other mappings, an `id` can be an address.
                ids = _ID_NAMES | {"id"} if "document_id" in value else _ID_NAMES
                pairs = [(clean(k), v if k in ids else clean(v), k, v) for k, v in value.items()]
                if all(new_k is k and new_v is v for new_k, new_v, k, v in pairs):
                    return value
                cleaned: dict[Any, Any] = {}
                for new_k, new_v, _, _ in pairs:
                    key, n = new_k, len(cleaned)
                    while key in cleaned:  # two addresses that became the same text
                        n += 1
                        key = f"{new_k} ({n})"
                    cleaned[key] = new_v
                return cleaned
            if isinstance(value, (list, tuple, set, frozenset)):
                items = [clean(item) for item in value]
                if all(new is item for new, item in zip(items, value, strict=True)):
                    return value
                return tuple(items) if isinstance(value, tuple) else type(value)(items)
            if is_dataclass(value) and not isinstance(value, type):
                changed = {}
                for f in fields(value):
                    if f.name == "id" or f.name in _ID_NAMES:
                        continue
                    old = getattr(value, f.name)
                    if (new := clean(old)) is not old:
                        changed[f.name] = new
                return replace(value, **changed) if changed else value
            return value

        return clean(value), tuple(kinds)

    def rewrite(
        self, text: str, findings: list[PIIFinding], *, action: str | None = None
    ) -> PIIResult:
        """The second half of :meth:`redact`, for a stream: only it knows which
        findings are complete, and rewriting one that is still arriving lets the
        rest of the value through."""
        if not findings:
            return PIIResult(text=text)

        mode = action or self.settings.pii_action
        if mode == "flag":
            return PIIResult(text=text, findings=findings, flagged=True)
        key = _hash_key(self.settings) if mode == "hash" else b""

        out: list[str] = []
        cursor = 0
        for f in findings:
            out.append(text[cursor : f.start])
            if mode == "hash":
                digest = hmac.digest(key, f.value.encode(), "sha256").hex()[:12]
                out.append(f"[{f.entity}:{digest}]")
            else:
                out.append(f"[{f.entity}_REDACTED]")
            cursor = f.end
        out.append(text[cursor:])
        log.info("pii_redacted", entities=[f.entity for f in findings], count=len(findings))
        return PIIResult(text="".join(out), findings=findings)
