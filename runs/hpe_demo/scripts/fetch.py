"""Download the AOS-CX 8100 release notes (Enhancements, Resolved Issues, Known Issues per version) as plain-text documents."""
import json, re, sys, time, html, urllib.request
from pathlib import Path

D = Path(sys.argv[1])
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"
toc = json.loads((D / "raw/toc-8100.json").read_text())
SECTIONS = ("Enhancements", "Resolved Issues", "Known Issues")

def text(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
    h = re.sub(r"(?i)</(p|tr|li|h\d|div|section|table)>", "\n", h)
    h = re.sub(r"(?i)</t[dh]>", " | ", h)
    h = re.sub(r"<[^>]+>", " ", h)
    h = html.unescape(h)
    return "\n".join(" ".join(l.split()) for l in h.splitlines() if l.strip())

docs = []
for branch in toc:
    for ver in branch["children"] or []:
        v = ver["topicName"].strip()
        if not re.fullmatch(r"10\.\d+\.\d+", v):
            continue
        for sec in ver["children"] or []:
            name = next((s for s in SECTIONS if sec["topicName"].strip().startswith(s)), None)
            if not name:
                continue
            out = D / "docs" / f"{v}-{name.replace(' ', '-').lower()}.txt"
            if not out.exists():
                req = urllib.request.Request(sec["topicLink"], headers={"User-Agent": UA})
                body = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
                if body.lstrip().startswith("{"):
                    body = json.loads(body)["page_html"]
                out.parent.mkdir(parents=True, exist_ok=True)
                body = text(body)
                body = re.sub(r"\nAOS-CX 10\.\d+\.\d+\s*$", "", body)
                out.write_text(f"AOS-CX 8100 Release Notes, version {v}: {name}\n" + body + "\n")
                time.sleep(0.4)
            docs.append({"version": v, "section": name, "file": out.name, "url": sec["topicLink"]})
(D / "documents.json").write_text(json.dumps(docs, indent=1))
print(len(docs))
