import io
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from pypdf import PdfReader
from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject

from .common import Finding, noisy_or
from .url_rules import analyze_url, extract_urls

logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED_TYPES = ("pdf", "txt")
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 30
MAX_TEXT = 50000
MAX_NODES = 20000
MIN_WORDS = 20
WORD_RE = re.compile(r"[^\W\d_]{2,}")

RISKY_INNER_EXTENSIONS = {
    "exe", "scr", "js", "vbs", "bat", "cmd", "jar", "iso", "img", "zip", "rar", "7z",
    "docm", "xlsm", "hta", "lnk", "html", "htm", "msi", "ps1",
}


@dataclass
class AttachmentReport:
    name: str
    kind: str
    size: int
    text: str = ""
    pages: int = 0
    links: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    error: str = ""
    ml_probability: Optional[float] = None
    top_terms: list = field(default_factory=list)
    risk_score: float = 0.0
    risk_level: str = "Low"

    @property
    def score(self):
        return noisy_or(f.weight for f in self.findings)

    @property
    def words(self):
        return len(WORD_RE.findall(self.text))

    def to_dict(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "size": self.size,
            "pages": self.pages,
            "words": self.words,
            "links": self.links,
            "rule_score": round(self.score, 3),
            "ml_probability": None if self.ml_probability is None else round(self.ml_probability, 3),
            "risk_score": round(self.risk_score, 3),
            "risk_level": self.risk_level,
            "findings": [f.to_dict() for f in self.findings],
            "error": self.error,
        }


def file_kind(name):
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def name_findings(name):
    parts = name.lower().split(".")
    if len(parts) >= 3 and parts[-2] in RISKY_INNER_EXTENSIONS:
        return [Finding("Misleading file name", "Attachment", 0.35,
                        f"{name} hides a .{parts[-2]} file name behind a .{parts[-1]} ending.")]
    return []


def _walk_pdf(root):
    seen, stack, nodes = set(), [root], 0
    while stack and nodes < MAX_NODES:
        obj = stack.pop()
        nodes += 1
        if isinstance(obj, IndirectObject):
            if obj.idnum in seen:
                continue
            seen.add(obj.idnum)
            try:
                obj = obj.get_object()
            except Exception:
                continue
        if isinstance(obj, DictionaryObject):
            yield obj
            stack.extend(obj.values())
        elif isinstance(obj, ArrayObject):
            stack.extend(obj)


def _resolve(value):
    try:
        return value.get_object() if value is not None else None
    except Exception:
        return None


def _as_text(value):
    value = _resolve(value)
    if value is None:
        return ""
    try:
        if hasattr(value, "get_data"):
            return value.get_data().decode("latin-1", errors="ignore")
        if isinstance(value, bytes):
            return value.decode("latin-1", errors="ignore")
        return str(value)
    except Exception:
        return ""


def _pdf_structure(reader):
    flags, links, embedded = set(), [], []
    root = reader.trailer.get("/Root")
    if root is None:
        return flags, links, embedded
    root_obj = _resolve(root)
    if not isinstance(root_obj, DictionaryObject):
        return flags, links, embedded
    if "/OpenAction" in root_obj:
        flags.add("open_action")
    for obj in _walk_pdf(root):
        action = _resolve(obj.get("/S"))
        if action == "/Launch":
            flags.add("launch")
        elif action == "/JavaScript" or "/JS" in obj:
            flags.add("javascript")
            links += extract_urls(_as_text(obj.get("/JS")))
        elif action == "/SubmitForm":
            flags.add("submit")
            links += extract_urls(_as_text(obj.get("/F")))
        if "/AA" in obj:
            flags.add("open_action")
        if "/URI" in obj:
            uri = _as_text(obj.get("/URI")).strip()
            if uri:
                links.append(uri)
        if "/EF" in obj:
            embedded.append(_as_text(obj.get("/UF")) or _as_text(obj.get("/F")) or "unnamed file")
    names = _resolve(root_obj.get("/Names"))
    if isinstance(names, DictionaryObject) and "/JavaScript" in names:
        flags.add("javascript")
    return flags, list(dict.fromkeys(links))[:25], embedded


def _scan_pdf(report, data):
    add = report.findings.append
    if b"%PDF" not in data[:1024]:
        add(Finding("File content does not match its type", "Attachment", 0.45,
                    f"{report.name} is named as a PDF but does not contain PDF data."))
        return
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            add(Finding("Password-protected PDF", "Attachment", 0.35,
                        f"{report.name} is locked with a password, which is often used to hide content from scanners."))
            return
        report.pages = len(reader.pages)
        flags, report.links, embedded = _pdf_structure(reader)
        texts, total = [], 0
        for page in reader.pages[:MAX_PAGES]:
            try:
                chunk = page.extract_text() or ""
            except Exception:
                chunk = ""
            texts.append(chunk)
            total += len(chunk)
            if total >= MAX_TEXT:
                break
        report.text = "\n".join(texts)[:MAX_TEXT]
    except Exception:
        add(Finding("Damaged or unreadable PDF", "Attachment", 0.25,
                    f"{report.name} could not be read as a normal PDF."))
        return

    if "launch" in flags:
        add(Finding("PDF tries to start a program", "Attachment", 0.65,
                    f"{report.name} contains a Launch action that can run a file on the computer."))
    if "javascript" in flags:
        add(Finding("PDF contains JavaScript", "Attachment", 0.45,
                    f"{report.name} contains JavaScript, which normal documents rarely need."))
    if "open_action" in flags and not flags & {"launch", "javascript"}:
        add(Finding("PDF runs an action when opened", "Attachment", 0.25,
                    f"{report.name} performs an action automatically when it is opened."))
    if "submit" in flags:
        add(Finding("PDF form sends data to a website", "Attachment", 0.3,
                    f"{report.name} contains a form that submits what you type to a web address."))
    if embedded:
        risky = [e for e in embedded if file_kind(e) in RISKY_INNER_EXTENSIONS]
        if risky:
            add(Finding("PDF hides a dangerous file", "Attachment", 0.65,
                        f"{report.name} contains embedded files: {', '.join(risky[:3])}."))
        else:
            add(Finding("PDF contains embedded files", "Attachment", 0.3,
                        f"{report.name} contains embedded files: {', '.join(embedded[:3])}."))
    if report.links and report.words < MIN_WORDS:
        add(Finding("Little text but contains links", "Attachment", 0.25,
                    f"{report.name} has almost no readable text but links to {len(report.links)} address(es). "
                    "Phishing PDFs often show a picture with a single clickable link."))


def _decode_text(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _scan_txt(report, data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        report.text = _decode_text(data)[:MAX_TEXT]
        return
    if b"\x00" in data[:4096] or data[:2] == b"MZ" or data[:4] == b"%PDF":
        report.findings.append(Finding("File content does not match its type", "Attachment", 0.45,
                                       f"{report.name} is named as a text file but contains binary data."))
        return
    report.text = _decode_text(data)[:MAX_TEXT]


def analyze_attachment(name, data):
    name = (name or "attachment").strip()
    kind = file_kind(name)
    report = AttachmentReport(name=name, kind=kind, size=len(data))
    if kind not in SUPPORTED_TYPES:
        report.error = f"Only {', '.join('.' + t for t in SUPPORTED_TYPES)} files can be scanned."
        return report
    if len(data) > MAX_BYTES:
        report.error = f"File is larger than {MAX_BYTES // (1024 * 1024)} MB and was not scanned."
        return report
    if not data:
        report.error = "File is empty."
        return report

    report.findings += name_findings(name)
    if kind == "pdf":
        _scan_pdf(report, data)
    else:
        _scan_txt(report, data)
    for link in report.links:
        for f in analyze_url(link).findings:
            report.findings.append(Finding(f.name, f.category, f.weight, f"In {name}: {f.detail}"))
    return report
