"""Unified Document Ingestion -> Diff Cleaning -> Knowledge Graph -> Hybrid RAG.

Fuses `omnidocs-pipeline` (PDF extraction + low-text OCR fallback + sliding-window
boilerplate cleaning + difflib incremental diff + bilingual KG triple extraction
with JSONL/GraphML/Cypher export) and `language-mentor-rag` (Chinese unigram/bigram
+ English word BM25 + TF-IDF cosine hybrid RAG) directly on `NexusDB`.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .db import NexusDB
from .gateway import ModelGateway, scrub_pii

DEFAULT_LOW_TEXT_THRESHOLD = 30
_WS_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_CN_PAGE_RE = re.compile(r"第\s*\d+\s*页(?:\s*/\s*共\s*\d+\s*页)?")
_EN_PAGE_RE = re.compile(r"\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PAGE_MARKER_RE = re.compile(r"^\s*(?:##\s*第\s*(\d+)\s*页\s*|===\s*PAGE\s+(\d+)\s*===)\s*$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_WORD_OR_CJK_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+-]*")
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_EN_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "with", "your", "you",
    }
)


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


# ======================================================================
# Pluggable OCR Adapters
# ======================================================================


@dataclass(slots=True)
class OCRResult:
    text: str
    backend: str
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class OCRAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def extract_image(
        self, image_bytes: bytes, *, filename: str = "page.png", page_number: int = 1
    ) -> OCRResult: ...


class MockOCRAdapter(OCRAdapter):
    name = "mock"

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.responses = dict(responses or {})

    def is_available(self) -> bool:
        return True

    def extract_image(
        self, image_bytes: bytes, *, filename: str = "page.png", page_number: int = 1
    ) -> OCRResult:
        key = f"page:{page_number}"
        if filename in self.responses:
            return OCRResult(self.responses[filename], self.name, 1.0, {"page_number": page_number})
        if key in self.responses:
            return OCRResult(self.responses[key], self.name, 1.0, {"page_number": page_number})
        text = (
            f"[MOCK-OCR] 第 {page_number} 页图像 {filename} ({len(image_bytes)} bytes) "
            "已检测到低文本扫描页；接入 Tesseract / PaddleOCR / MiniCPM-V 后可执行真实识别。"
        )
        return OCRResult(
            text=text,
            backend=self.name,
            confidence=0.0,
            metadata={"filename": filename, "page_number": page_number, "size_bytes": len(image_bytes)},
            warnings=["mock_fallback_used"],
        )


class TesseractOCRAdapter(OCRAdapter):
    name = "tesseract"

    def __init__(self, lang: str = "chi_sim+eng", binary: str = "tesseract") -> None:
        self.lang = lang
        self.binary = binary

    def is_available(self) -> bool:
        return shutil.which(self.binary) is not None

    def extract_image(
        self, image_bytes: bytes, *, filename: str = "page.png", page_number: int = 1
    ) -> OCRResult:
        if not self.is_available():
            raise RuntimeError(f"Tesseract binary '{self.binary}' not found in PATH.")
        suffix = Path(filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [self.binary, str(tmp_path), "stdout", "-l", self.lang],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                check=False, timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Tesseract exit {proc.returncode}: {proc.stderr.strip()}")
            return OCRResult(proc.stdout.strip(), self.name, metadata={"page_number": page_number})
        finally:
            tmp_path.unlink(missing_ok=True)


class PaddleOCRAdapter(OCRAdapter):
    name = "paddleocr"

    def is_available(self) -> bool:
        return importlib.util.find_spec("paddleocr") is not None

    def extract_image(
        self, image_bytes: bytes, *, filename: str = "page.png", page_number: int = 1
    ) -> OCRResult:
        if not self.is_available():
            raise RuntimeError("PaddleOCR is not installed.")
        from paddleocr import PaddleOCR  # type: ignore[import-not-found]

        engine = PaddleOCR(use_angle_cls=True, lang="ch")
        suffix = Path(filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = Path(tmp.name)
        try:
            res = engine.ocr(str(tmp_path), cls=True)
            lines = [str(it[1][0]) for blk in (res or []) for it in (blk or []) if len(it) >= 2 and it[1]]
            return OCRResult("\n".join(lines).strip(), self.name, metadata={"page_number": page_number})
        finally:
            tmp_path.unlink(missing_ok=True)


class MiniCPMVHttpAdapter(OCRAdapter):
    name = "minicpm-v"

    def __init__(self, endpoint: str | None = None, model: str | None = None) -> None:
        self.endpoint = endpoint or os.getenv("MINICPMV_ENDPOINT", "")
        self.model = model or os.getenv("MINICPMV_MODEL", "openbmb/MiniCPM-V-2_6")

    def is_available(self) -> bool:
        return bool(self.endpoint)

    def extract_image(
        self, image_bytes: bytes, *, filename: str = "page.png", page_number: int = 1
    ) -> OCRResult:
        if not self.endpoint:
            raise RuntimeError("MINICPMV_ENDPOINT not configured.")
        encoded = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请忠实转录图片中的文字与表格为 Markdown。"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                    ],
                }
            ],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return OCRResult(str(content).strip(), self.name, metadata={"page_number": page_number})


def build_ocr_adapter(backend: str = "mock", allow_fallback: bool = True) -> OCRAdapter:
    mapping: dict[str, type[OCRAdapter]] = {
        "mock": MockOCRAdapter,
        "tesseract": TesseractOCRAdapter,
        "paddleocr": PaddleOCRAdapter,
        "minicpm-v": MiniCPMVHttpAdapter,
    }
    key = backend.strip().lower()
    cls = mapping.get(key)
    if cls is None:
        return MockOCRAdapter()
    inst = cls()
    if not inst.is_available() and allow_fallback:
        return MockOCRAdapter()
    return inst


def extract_pdf_document(
    pdf_path: str | Path,
    *,
    low_text_threshold: int = DEFAULT_LOW_TEXT_THRESHOLD,
    ocr_adapter: OCRAdapter | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract PDF pages using pypdf with low-text image detection and optional OCR."""
    source = Path(pdf_path)
    if not source.exists():
        raise FileNotFoundError(f"PDF file not found: {source}")
    sha = compute_file_sha256(source)
    ocr_name = ocr_adapter.name if ocr_adapter else "none"
    cache_file = Path(cache_dir) / f"{sha[:16]}_t{low_text_threshold}_{ocr_name}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["cache_hit"] = True
        return cached

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required for PDF extraction (pip install pypdf).") from exc

    t0 = time.perf_counter()
    reader = PdfReader(str(source))
    meta_title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()
    title = meta_title or source.stem

    pages: list[dict[str, Any]] = []
    low_text_pages: list[int] = []
    image_count = 0
    md_sections: list[str] = [f"# {title}"]
    raw_sections: list[str] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        except Exception:
            raw_text = ""
        non_ws = len(_WS_RE.sub("", raw_text))
        try:
            images = list(getattr(page, "images", []) or [])
        except Exception:
            images = []
        image_count += len(images)
        is_low_text = non_ws < low_text_threshold
        ocr_applied = False
        if is_low_text:
            low_text_pages.append(page_idx)
            if ocr_adapter is not None and images:
                ocr_texts: list[str] = []
                for idx, img in enumerate(images, 1):
                    data = bytes(getattr(img, "data", b""))
                    name = str(getattr(img, "name", f"p{page_idx}_img{idx}.png"))
                    if data:
                        ocr_texts.append(ocr_adapter.extract_image(data, filename=name, page_number=page_idx).text)
                if ocr_texts:
                    merged = "\n\n".join(ocr_texts)
                    raw_text = f"{raw_text}\n\n{merged}".strip() if raw_text else merged
                    ocr_applied = True
        raw_sections.append(f"## 第 {page_idx} 页\n{raw_text}")
        md_sections.append(f"## 第 {page_idx} 页\n\n{raw_text or '(空页 / 未识别)'}")
        pages.append(
            {
                "page_number": page_idx,
                "char_count": len(raw_text),
                "non_ws_char_count": non_ws,
                "is_low_text": is_low_text,
                "image_count": len(images),
                "ocr_applied": ocr_applied,
            }
        )

    result = {
        "source_name": source.name,
        "title": title,
        "sha256": sha,
        "page_count": len(pages),
        "chars_total": sum(p["char_count"] for p in pages),
        "low_text_pages": low_text_pages,
        "image_count": image_count,
        "ocr_backend": ocr_name,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "raw_text": "\n\n".join(raw_sections),
        "markdown": "\n\n".join(md_sections),
        "pages": pages,
        "cache_hit": False,
    }
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# ======================================================================
# Sliding-window Boilerplate Removal & Incremental Diff
# ======================================================================


def normalize_line(line: str, *, mask_numbers: bool = False) -> str:
    text = unicodedata.normalize("NFKC", line)
    text = _ZERO_WIDTH_RE.sub("", text).replace("\u3000", " ").strip()
    text = _WS_RE.sub(" ", text)
    if mask_numbers:
        text = _CN_PAGE_RE.sub("第#页", text)
        text = _EN_PAGE_RE.sub("page #", text)
        text = _ISO_DATE_RE.sub("#-#-#", text)
        text = _TIME_RE.sub("#:#", text)
    return text.lower()


def split_into_pages(text: str) -> list[tuple[str | None, list[str]]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\f" in normalized:
        return [(f"=== PAGE {i} ===", chunk.split("\n")) for i, chunk in enumerate(normalized.split("\f"), 1)]
    pages: list[tuple[str | None, list[str]]] = []
    cur_marker: str | None = None
    cur_lines: list[str] = []
    for line in normalized.split("\n"):
        if _PAGE_MARKER_RE.match(line):
            if cur_marker is not None or any(l.strip() for l in cur_lines):
                pages.append((cur_marker, cur_lines))
            cur_marker = line.strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_marker is not None or cur_lines:
        pages.append((cur_marker, cur_lines))
    return pages


def _detect_boilerplate(
    pages: Sequence[tuple[str | None, list[str]]],
    *,
    window_size: int = 3,
    min_page_ratio: float = 0.5,
    min_occurrences: int = 2,
    rolling_window_pages: int = 5,
) -> tuple[set[tuple[int, int]], list[dict[str, Any]]]:
    if len(pages) < min_occurrences or window_size <= 0:
        return set(), []
    occ: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for page_idx, (_marker, lines) in enumerate(pages):
        non_empty = [
            (li, ln) for li, ln in enumerate(lines)
            if ln.strip() and not ln.strip().startswith(("```", "#"))
        ]
        if not non_empty:
            continue
        margin = min(window_size, max(1, len(non_empty) // 3))
        header_slice = non_empty[:margin]
        header_set = {idx for idx, _ in header_slice}
        footer_slice = [(idx, ln) for idx, ln in non_empty[-margin:] if idx not in header_set]
        for li, ln in header_slice:
            norm = normalize_line(ln, mask_numbers=True)
            if norm and len(norm) <= 120:
                fp = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
                occ[fp].append((page_idx, li, "header", ln.strip()))
        for li, ln in footer_slice:
            norm = normalize_line(ln, mask_numbers=True)
            if norm and len(norm) <= 120:
                fp = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
                occ[fp].append((page_idx, li, "footer", ln.strip()))

    drops: set[tuple[int, int]] = set()
    entries: list[dict[str, Any]] = []
    threshold = max(min_occurrences, int(len(pages) * min_page_ratio + 0.9999))
    for fp, hits in occ.items():
        distinct = sorted({p for p, _, _, _ in hits})
        is_global = len(distinct) >= threshold
        is_rolling = False
        if not is_global and rolling_window_pages >= 2 and len(distinct) >= min_occurrences:
            left = 0
            for right in range(len(distinct)):
                while distinct[right] - distinct[left] >= rolling_window_pages:
                    left += 1
                if right - left + 1 >= max(min_occurrences, min(3, rolling_window_pages)):
                    is_rolling = True
                    break
        if not (is_global or is_rolling):
            continue
        positions = {pos for _, _, pos, _ in hits}
        for pi, li, _, _ in hits:
            drops.add((pi, li))
        entries.append(
            {
                "fingerprint": fp,
                "sample_text": hits[0][3],
                "position": next(iter(positions)) if len(positions) == 1 else "window",
                "occurrences": len(hits),
                "pages": [p + 1 for p in distinct],
            }
        )
    entries.sort(key=lambda e: (-e["occurrences"], e["sample_text"]))
    return drops, entries


def _shingles(text: str, n: int = 3) -> set[str]:
    tokens = _WORD_OR_CJK_RE.findall(normalize_line(text))
    if not tokens:
        return set()
    if len(tokens) < n:
        return {"".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def clean_document_text(text: str, *, window_size: int = 3, min_page_ratio: float = 0.5) -> dict[str, Any]:
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    pages = split_into_pages(text)
    drops, bp_entries = _detect_boilerplate(pages, window_size=window_size, min_page_ratio=min_page_ratio)

    bp_removed = 0
    exact_removed = 0
    near_removed = 0
    seen_hashes: set[str] = set()
    out_lines: list[str] = []

    for pi, (marker, lines) in enumerate(pages):
        if marker is not None:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append(marker)
        in_fence = False
        for li, raw_line in enumerate(lines):
            if (pi, li) in drops:
                bp_removed += 1
                continue
            stripped = raw_line.strip()
            if _FENCE_RE.match(stripped):
                in_fence = not in_fence
                out_lines.append(raw_line.rstrip())
                continue
            if not stripped:
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                continue
            if in_fence or stripped.startswith("#") or _TABLE_SEP_RE.match(stripped):
                out_lines.append(raw_line.rstrip())
                continue
            norm = normalize_line(raw_line)
            if len(norm) >= 8:
                h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    exact_removed += 1
                    continue
                seen_hashes.add(h)
            out_lines.append(raw_line.rstrip())

    # Near-duplicate paragraph sliding window
    recent: deque[set[str]] = deque(maxlen=50)
    final_lines: list[str] = []
    para_buf: list[str] = []
    in_fence = False

    def _flush() -> None:
        nonlocal near_removed
        if not para_buf:
            return
        joined = " ".join(l.strip() for l in para_buf).strip()
        if len(joined) >= 30 and not joined.startswith(("#", "|", ">", "```", "===")):
            cur = _shingles(joined)
            if cur and any(_jaccard(cur, prev) >= 0.88 for prev in recent):
                near_removed += 1
                para_buf.clear()
                return
            if cur:
                recent.append(cur)
        final_lines.extend(para_buf)
        para_buf.clear()

    for line in out_lines:
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            _flush()
            in_fence = not in_fence
            final_lines.append(line)
            continue
        if in_fence or not stripped or stripped.startswith(("#", "==", "|")):
            _flush()
            final_lines.append(line)
            continue
        para_buf.append(line)
    _flush()

    compact: list[str] = []
    for line in final_lines:
        if line == "" and (not compact or compact[-1] == ""):
            continue
        compact.append(line)
    while compact and compact[-1] == "":
        compact.pop()

    cleaned = "\n".join(compact) + ("\n" if compact else "")
    return {
        "cleaned_text": cleaned,
        "stats": {
            "original_lines": len(raw_lines),
            "cleaned_lines": len(compact),
            "original_chars": len(text),
            "cleaned_chars": len(cleaned),
            "boilerplate_removed": bp_removed,
            "exact_duplicates_removed": exact_removed,
            "near_duplicates_removed": near_removed,
            "page_count": len(pages),
            "boilerplate_entries": bp_entries,
        },
    }


def compute_diff_report(
    old_cleaned: str,
    new_cleaned: str,
    old_label: str = "old",
    new_label: str = "new",
    context_lines: int = 3,
) -> dict[str, Any]:
    old_lines = old_cleaned.splitlines()
    new_lines = new_cleaned.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            old_lines, new_lines, fromfile=old_label, tofile=new_label, n=context_lines, lineterm=""
        )
    )
    added: list[str] = []
    removed: list[str] = []
    hunks = 0
    for line in diff_lines:
        if line.startswith("@@"):
            hunks += 1
        elif line.startswith("+") and not line.startswith("+++") and line[1:].strip():
            added.append(line[1:].strip())
        elif line.startswith("-") and not line.startswith("---") and line[1:].strip():
            removed.append(line[1:].strip())
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    unchanged = sum(b.size for b in matcher.get_matching_blocks())
    similarity = round(matcher.ratio(), 4)
    unified = "\n".join(diff_lines)
    md = [
        f"# 文档增量 Diff 报告（{old_label} → {new_label}）",
        "",
        f"- 相似度：`{similarity:.2%}` · Hunks：`{hunks}` · 新增：`{len(added)}` · 删除：`{len(removed)}` · 未变：`{unchanged}`",
        "",
    ]
    if added:
        md.append("## 新增要点")
        md.extend(f"- `+ {line}`" for line in added[:12])
        md.append("")
    if removed:
        md.append("## 删除要点")
        md.extend(f"- `- {line}`" for line in removed[:12])
        md.append("")
    md.extend(["```diff", unified or "(no differences)", "```"])
    return {
        "old_label": old_label,
        "new_label": new_label,
        "added_lines": len(added),
        "removed_lines": len(removed),
        "unchanged_lines": unchanged,
        "hunks_count": hunks,
        "similarity_ratio": similarity,
        "added_samples": added[:12],
        "removed_samples": removed[:12],
        "unified_diff": unified,
        "summary_markdown": "\n".join(md),
    }


# ======================================================================
# Bilingual Entity-Relation Triple Extraction + JSONL / GraphML / Cypher
# ======================================================================

_SENTENCE_SPLIT_RE = re.compile(r"[。；;！!\n]+|(?<!\d)\.(?!\d)\s+")
_TRIM_EDGE_RE = re.compile(r"^[\s\-*•·>:\"'`“”‘’（(【\[]+|[\s,，。；;：:\"'`“”‘’）)】\]]+$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_ENTITY_TYPE_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:neo4j|redis|postgresql|mysql|sqlite|mongodb|elasticsearch)\b|图数据库|数据库", re.IGNORECASE), "Database"),
    (re.compile(r"\b(?:pdf|markdown|md|jsonl|json|graphml|cypher|csv|yaml|xml|html|eml)\b", re.IGNORECASE), "Format"),
    (re.compile(r"\b(?:celery|docker|kubernetes|k8s|nginx|fastapi|flask|worker|webhook)\b|服务|队列|集群", re.IGNORECASE), "Service"),
    (re.compile(r"\b(?:pypdf|paddleocr|tesseract|minicpm-?v|openai|deepseek|ollama|python|difflib|bm25|tf-idf|qlora)\b|模型|引擎|适配器|模块|流水线|解析器|提取器|清洗器|网关", re.IGNORECASE), "Component"),
    (re.compile(r"文档|报告|知识图谱|三元组|索引|清单|摘要|模板", re.IGNORECASE), "Artifact"),
]

_CN_RULES: list[tuple[re.Pattern[str], str, float]] = [
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:采用|使用|基于|依赖|集成|调用|接入)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "USES", 0.82),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:部署于|运行在|托管于)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "DEPLOYED_ON", 0.84),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:导出为|转换为|输出为|生成)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "EXPORTS_TO", 0.80),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:存储在|写入|持久化到)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "STORED_IN", 0.83),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:支持|包含|涵盖|提供)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "SUPPORTS", 0.74),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:负责|用于|执行|调度)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "PERFORMS", 0.76),
    (re.compile(r"(?P<s>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,32}?)\s*(?:属于|隶属于)\s*(?P<o>[A-Za-z0-9\u4e00-\u9fff_\-\./+#]{2,36})"), "BELONGS_TO", 0.78),
]

_EN_RULES: list[tuple[re.Pattern[str], str, float]] = [
    (re.compile(r"\b(?P<s>[A-Za-z][A-Za-z0-9_\-\.]{1,30}(?:\s+[A-Za-z0-9_\-\.]+){0,2})\s+(?:uses|depends on|relies on|integrates|is powered by|is built with)\s+(?P<o>[A-Za-z0-9][A-Za-z0-9_\-\./+#]*(?:\s+[A-Za-z0-9_\-\./+#]+){0,2})", re.IGNORECASE), "USES", 0.82),
    (re.compile(r"\b(?P<s>[A-Za-z][A-Za-z0-9_\-\.]{1,30}(?:\s+[A-Za-z0-9_\-\.]+){0,2})\s+(?:exports to|outputs|generates|converts to)\s+(?P<o>[A-Za-z0-9][A-Za-z0-9_\-\./+#]*(?:\s+[A-Za-z0-9_\-\./+#]+){0,2})", re.IGNORECASE), "EXPORTS_TO", 0.80),
    (re.compile(r"\b(?P<s>[A-Za-z][A-Za-z0-9_\-\.]{1,30}(?:\s+[A-Za-z0-9_\-\.]+){0,2})\s+(?:deployed on|runs on|stores in|persists to)\s+(?P<o>[A-Za-z0-9][A-Za-z0-9_\-\./+#]*(?:\s+[A-Za-z0-9_\-\./+#]+){0,2})", re.IGNORECASE), "DEPLOYED_ON", 0.82),
    (re.compile(r"\b(?P<s>[A-Za-z][A-Za-z0-9_\-\.]{1,30}(?:\s+[A-Za-z0-9_\-\.]+){0,2})\s+(?:supports|includes|provides|orchestrates|contains)\s+(?P<o>[A-Za-z0-9][A-Za-z0-9_\-\./+#]*(?:\s+[A-Za-z0-9_\-\./+#]+){0,2})", re.IGNORECASE), "SUPPORTS", 0.74),
]

_STOP_ENTITIES = {
    "it", "this", "that", "they", "we", "you", "the", "a", "an",
    "它", "这", "那", "我们", "系统默认", "并且", "同时", "通过", "可以", "需要", "如果", "支持", "使用",
    "本段内容", "段内容", "该系统", "系统", "内容", "默认",
}
_CN_CLAUSE_TAIL_RE = re.compile(r"(?:用于|以支持|以实现|来实现|解析|补全|移除|提取|降低|完成|验证|调用|并计算|并实现|并在|实现|发出).*$")
_EN_CLAUSE_TAIL_RE = re.compile(r"\s+(?:for|via|with|to|in|into|on|and|by|which|that)\b.*$", re.IGNORECASE)
_CN_SUBJECT_PREFIX_RE = re.compile(r"^(?:新增特性[：:]|支持|并且|并|且|同时|以及|通过|由|将|把|在|从|为|该|当|若|如果)+")
_PREDICATE_MARKERS_RE = re.compile(r"(?:采用|使用|基于|依赖|集成|调用|接入|部署于|运行在|托管于|导出为|转换为|输出为|存储在|写入|持久化到)")


def infer_entity_type(name: str) -> str:
    for pattern, etype in _ENTITY_TYPE_HINTS:
        if pattern.search(name):
            return etype
    return "Entity"


def _clean_entity(raw: str, *, is_object: bool = False) -> str:
    text = _TRIM_EDGE_RE.sub("", raw.strip())
    if "：" in text:
        text = text.split("：")[-1].strip()
    if ":" in text and not text.startswith(("http:", "https:")):
        text = text.split(":")[-1].strip()
    text = _CN_SUBJECT_PREFIX_RE.sub("", text).strip()
    for sep in ("，", ",", "并", "且", "以及", "等"):
        if sep in text and len(text.split(sep)[0].strip()) >= 2:
            text = text.split(sep)[0].strip()
    if is_object:
        cn_t = _CN_CLAUSE_TAIL_RE.sub("", text).strip()
        if len(cn_t) >= 2:
            text = cn_t
        en_t = _EN_CLAUSE_TAIL_RE.sub("", text).strip()
        if len(en_t) >= 2:
            text = en_t
    return _TRIM_EDGE_RE.sub("", text)


def _is_valid_entity(name: str) -> bool:
    if len(name) < 2 or len(name) > 40 or name.lower() in _STOP_ENTITIES:
        return False
    return not bool(re.fullmatch(r"[\d\W_]+", name))


def extract_triples_rule(text: str) -> list[dict[str, Any]]:
    """Deterministic bilingual rule-based entity-relation triple extractor."""
    safe_text, _, _ = scrub_pii(text)
    current_page: int | None = None
    in_fence = False
    sentences: list[tuple[int | None, str]] = []

    for raw_line in safe_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw_line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue
        pm = _PAGE_MARKER_RE.match(stripped)
        if pm:
            current_page = int(pm.group(1) or pm.group(2))
            continue
        if stripped.startswith(("---", "|", "#", ">")):
            continue
        for sent in _SENTENCE_SPLIT_RE.split(stripped):
            s = sent.strip().lstrip("-*•· ").strip()
            if len(s) >= 6:
                sentences.append((current_page, s))

    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for page_num, sent in sentences:
        for pat, pred, conf in _CN_RULES + _EN_RULES:
            for match in pat.finditer(sent):
                raw_s = match.group("s")
                if _PREDICATE_MARKERS_RE.search(raw_s):
                    continue
                subj = _clean_entity(raw_s, is_object=False)
                obj = _clean_entity(match.group("o"), is_object=True)
                if not _is_valid_entity(subj) or not _is_valid_entity(obj) or subj.lower() == obj.lower():
                    continue
                key = (subj.lower(), pred, obj.lower())
                item = {
                    "subject": subj,
                    "subject_type": infer_entity_type(subj),
                    "predicate": pred,
                    "object": obj,
                    "object_type": infer_entity_type(obj),
                    "confidence": conf,
                    "source_page": page_num,
                    "evidence": sent[:160],
                    "extractor": "rule",
                }
                if key not in best or conf > best[key]["confidence"]:
                    best[key] = item

    return sorted(
        best.values(),
        key=lambda t: (t["source_page"] or 0, -t["confidence"], t["subject"], t["predicate"], t["object"]),
    )


def export_triples_jsonl(triples: Sequence[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(t, ensure_ascii=False) for t in triples]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def render_triples_graphml(triples: Sequence[dict[str, Any]]) -> str:
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")
    for kid, tgt, name, atype in (
        ("d0", "node", "label", "string"),
        ("d1", "node", "entity_type", "string"),
        ("d2", "edge", "predicate", "string"),
        ("d3", "edge", "confidence", "double"),
        ("d4", "edge", "source_page", "int"),
        ("d5", "edge", "evidence", "string"),
        ("d6", "edge", "extractor", "string"),
    ):
        ET.SubElement(root, f"{{{ns}}}key", {"id": kid, "for": tgt, "attr.name": name, "attr.type": atype})
    graph = ET.SubElement(root, f"{{{ns}}}graph", {"id": "nexus_kg", "edgedefault": "directed"})
    node_ids: dict[str, str] = {}

    def _node(name: str, etype: str) -> str:
        norm = name.lower()
        if norm in node_ids:
            return node_ids[norm]
        nid = f"n{len(node_ids) + 1}"
        node_ids[norm] = nid
        el = ET.SubElement(graph, f"{{{ns}}}node", {"id": nid})
        ET.SubElement(el, f"{{{ns}}}data", {"key": "d0"}).text = name
        ET.SubElement(el, f"{{{ns}}}data", {"key": "d1"}).text = etype
        return nid

    for idx, t in enumerate(triples, 1):
        s_id = _node(str(t["subject"]), str(t.get("subject_type", "Entity")))
        o_id = _node(str(t["object"]), str(t.get("object_type", "Entity")))
        edge = ET.SubElement(graph, f"{{{ns}}}edge", {"id": f"e{idx}", "source": s_id, "target": o_id})
        ET.SubElement(edge, f"{{{ns}}}data", {"key": "d2"}).text = str(t["predicate"])
        ET.SubElement(edge, f"{{{ns}}}data", {"key": "d3"}).text = f"{float(t.get('confidence', 0.75)):.4f}"
        if t.get("source_page") is not None:
            ET.SubElement(edge, f"{{{ns}}}data", {"key": "d4"}).text = str(t["source_page"])
        ET.SubElement(edge, f"{{{ns}}}data", {"key": "d5"}).text = str(t.get("evidence", ""))
        ET.SubElement(edge, f"{{{ns}}}data", {"key": "d6"}).text = str(t.get("extractor", "rule"))

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    import io

    buf = io.BytesIO()
    tree.write(buf, encoding="utf-8", xml_declaration=True)
    return buf.getvalue().decode("utf-8")


def _cypher_str(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace("'", "\\'").replace("\r", " ").replace("\n", " ")
    return f"'{escaped}'"


def render_triples_cypher(triples: Sequence[dict[str, Any]], jsonl_filename: str = "triples.jsonl") -> str:
    lines = [
        "// Nexus Agent OS Knowledge Graph — Neo4j 5 Community Cypher Import",
        "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE;",
        "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.entity_type);",
        f"// Optional APOC import: CALL apoc.load.json('file:///{jsonl_filename}') YIELD value AS row",
        "",
    ]
    if not triples:
        lines.append("// (no triples)")
        return "\n".join(lines) + "\n"
    lines.append("UNWIND [")
    for idx, t in enumerate(triples):
        page_lit = "null" if t.get("source_page") is None else str(t["source_page"])
        comma = "," if idx < len(triples) - 1 else ""
        lines.append(
            "  {"
            f"subject: {_cypher_str(str(t['subject']))}, "
            f"subject_type: {_cypher_str(str(t.get('subject_type', 'Entity')))}, "
            f"predicate: {_cypher_str(str(t['predicate']))}, "
            f"object: {_cypher_str(str(t['object']))}, "
            f"object_type: {_cypher_str(str(t.get('object_type', 'Entity')))}, "
            f"confidence: {float(t.get('confidence', 0.75)):.4f}, "
            f"source_page: {page_lit}, "
            f"evidence: {_cypher_str(str(t.get('evidence', '')))}, "
            f"extractor: {_cypher_str(str(t.get('extractor', 'rule')))}"
            f"}}{comma}"
        )
    lines.extend(
        [
            "] AS row",
            "MERGE (s:Entity {name: row.subject}) ON CREATE SET s.entity_type = row.subject_type",
            "MERGE (o:Entity {name: row.object}) ON CREATE SET o.entity_type = row.object_type",
            "MERGE (s)-[r:RELATION {type: row.predicate}]->(o)",
            "SET r.confidence = row.confidence, r.source_page = row.source_page, r.evidence = row.evidence, r.extractor = row.extractor;",
            "",
        ]
    )
    return "\n".join(lines)


# ======================================================================
# Bilingual BM25 + TF-IDF Hybrid RAG Index
# ======================================================================


def tokenize_bilingual_rag(text: str) -> list[str]:
    if not text:
        return []
    tokens: list[str] = []
    for match in _EN_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        if tok not in _EN_STOPWORDS and (len(tok) > 1 or tok.isdigit()):
            tokens.append(tok)
    for match in _ZH_RUN_RE.finditer(text):
        run = match.group(0)
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key.strip()] = [it.strip().strip("\"'") for it in val[1:-1].split(",") if it.strip()]
        else:
            meta[key.strip()] = val.strip("\"'")
    return meta, text[match.end() :]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        if self.section and self.section != self.title:
            return f"[{self.source} | {self.section}]"
        return f"[{self.source} | {self.title}]"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    bm25_score: float
    tfidf_score: float
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.source,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "citation": self.chunk.citation,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "snippet": self.snippet,
            "text": self.chunk.text,
            "metadata": self.chunk.metadata,
        }


def chunk_markdown(
    content: str,
    *,
    doc_id: str,
    source: str,
    chunk_size: int = 380,
    overlap: int = 60,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    front_meta, body = parse_frontmatter(content)
    base_meta = {**front_meta, **(extra_metadata or {})}
    title = str(base_meta.get("title") or Path(source).stem)
    cur_section = title
    sections: list[tuple[str, list[str]]] = []
    buf: list[str] = []
    for line in body.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            if buf:
                sections.append((cur_section, buf))
                buf = []
            if len(hm.group(1)) == 1:
                title = hm.group(2).strip()
            cur_section = hm.group(2).strip()
        else:
            buf.append(line)
    if buf:
        sections.append((cur_section, buf))

    chunks: list[Chunk] = []
    step = max(1, chunk_size - max(0, min(overlap, chunk_size // 2)))
    for sec_name, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}-c{len(chunks) + 1:03d}",
                        doc_id=doc_id,
                        source=source,
                        title=title,
                        section=sec_name,
                        text=piece,
                        metadata=dict(base_meta),
                    )
                )
            if start + chunk_size >= len(text):
                break
            start += step
    return chunks


def _matches_filter(chunk: Chunk, metadata_filter: dict[str, Any] | None) -> bool:
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        actual = chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if isinstance(actual, list):
                if not any(item in actual for item in expected):
                    return False
            elif actual not in expected:
                return False
        else:
            if isinstance(actual, list):
                if expected not in actual:
                    return False
            elif actual != expected:
                return False
    return True


def _build_snippet(text: str, query_tokens: set[str], max_len: int = 160) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    lowered = compact.lower()
    best_pos = 0
    for tok in sorted(query_tokens, key=len, reverse=True):
        if len(tok) < 2:
            continue
        idx = lowered.find(tok)
        if idx != -1:
            best_pos = max(0, idx - 30)
            break
    snip = compact[best_pos : best_pos + max_len]
    if best_pos > 0:
        snip = "..." + snip
    if best_pos + max_len < len(compact):
        snip = snip + "..."
    return snip


class HybridRAGIndex:
    """In-memory Okapi BM25 + TF-IDF cosine hybrid retriever backed by SQLite chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, bm25_weight: float = 0.55) -> None:
        self.k1 = k1
        self.b = b
        self.bm25_weight = max(0.0, min(1.0, bm25_weight))
        self.chunks: list[Chunk] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._idf_bm25: dict[str, float] = {}
        self._idf_tfidf: dict[str, float] = {}
        self._tfidf_vecs: list[dict[str, float]] = []
        self._tfidf_norms: list[float] = []
        self._avgdl: float = 0.0

    def replace_all(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._rebuild()

    def upsert_doc_chunks(self, doc_id: str, new_chunks: list[Chunk]) -> None:
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id] + list(new_chunks)
        self._rebuild()

    def _rebuild(self) -> None:
        self._doc_tf, self._doc_len, self._df = [], [], Counter()
        for ch in self.chunks:
            toks = tokenize_bilingual_rag(f"{ch.title} {ch.section} {ch.section} {ch.text}")
            tf = Counter(toks)
            self._doc_tf.append(tf)
            self._doc_len.append(len(toks))
            for t in tf:
                self._df[t] += 1
        n = len(self.chunks)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0
        self._idf_bm25 = {t: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) for t, df in self._df.items()}
        self._idf_tfidf = {t: math.log((1.0 + n) / (1.0 + df)) + 1.0 for t, df in self._df.items()}
        self._tfidf_vecs, self._tfidf_norms = [], []
        for tf in self._doc_tf:
            vec: dict[str, float] = {}
            sq = 0.0
            for t, c in tf.items():
                w = (1.0 + math.log(c)) * self._idf_tfidf[t]
                vec[t] = w
                sq += w * w
            self._tfidf_vecs.append(vec)
            self._tfidf_norms.append(math.sqrt(sq))

    def search(
        self,
        query: str,
        top_k: int = 4,
        metadata_filter: dict[str, Any] | None = None,
        min_score: float = 0.05,
    ) -> list[SearchResult]:
        if not self.chunks or not query.strip() or top_k <= 0:
            return []
        q_tokens = tokenize_bilingual_rag(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        q_vec = {
            t: (1.0 + math.log(c)) * self._idf_tfidf[t]
            for t, c in q_tf.items() if t in self._idf_tfidf
        }
        q_norm = math.sqrt(sum(w * w for w in q_vec.values()))

        cands: list[tuple[int, float, float]] = []
        for idx, ch in enumerate(self.chunks):
            if not _matches_filter(ch, metadata_filter):
                continue
            bm25 = 0.0
            if self._avgdl:
                tf = self._doc_tf[idx]
                norm_f = self.k1 * (1.0 - self.b + self.b * (self._doc_len[idx] / self._avgdl))
                for t, qf in q_tf.items():
                    f = tf.get(t, 0)
                    if f:
                        bm25 += self._idf_bm25.get(t, 0.0) * ((f * (self.k1 + 1.0)) / (f + norm_f)) * (1.0 + 0.1 * (qf - 1))
            d_norm = self._tfidf_norms[idx]
            tfidf = (sum(w * self._tfidf_vecs[idx].get(t, 0.0) for t, w in q_vec.items()) / (q_norm * d_norm)) if (q_norm and d_norm) else 0.0
            if bm25 > 0.0 or tfidf > 0.0:
                cands.append((idx, bm25, tfidf))
        if not cands:
            return []
        max_b = max(c[1] for c in cands) or 1.0
        max_t = max(c[2] for c in cands) or 1.0
        tw = 1.0 - self.bm25_weight
        q_set = set(q_tokens)
        results: list[SearchResult] = []
        for idx, bm25, tfidf in cands:
            fused = self.bm25_weight * (bm25 / max_b) + tw * (tfidf / max_t)
            if fused < min_score:
                continue
            ch = self.chunks[idx]
            results.append(SearchResult(ch, fused, bm25, tfidf, _build_snippet(ch.text, q_set)))
        results.sort(key=lambda r: (r.score, r.bm25_score, r.tfidf_score), reverse=True)
        return results[:top_k]

    def stats(self) -> dict[str, Any]:
        return {
            "chunk_count": len(self.chunks),
            "source_count": len({c.source for c in self.chunks}),
            "vocab_size": len(self._df),
            "avg_chunk_tokens": round(self._avgdl, 1),
        }


# ======================================================================
# Unified KnowledgeEngine (DB + Cleaning + Diff + KG + Hybrid RAG)
# ======================================================================


class KnowledgeEngine:
    """Single source of truth for document ingestion, diffs, KG triples, and RAG."""

    def __init__(
        self,
        db: NexusDB,
        gateway: ModelGateway | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.db = db
        self.gateway = gateway
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.rag = HybridRAGIndex()
        self.reload_from_db()

    def reload_from_db(self) -> int:
        rows = self.db.load_all_chunks()
        chunks = [
            Chunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                source=r["source"],
                title=r["title"],
                section=r["section"],
                text=r["text"],
                metadata=r["metadata"],
            )
            for r in rows
        ]
        self.rag.replace_all(chunks)
        return len(chunks)

    def _stable_doc_id(self, source_name: str, version_tag: str) -> str:
        raw = f"{source_name}::{version_tag}".encode("utf-8")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", Path(source_name).stem).strip("-").lower() or "doc"
        return f"doc-{slug[:24]}-{hashlib.sha256(raw).hexdigest()[:8]}"

    def ingest_file(
        self,
        path: str | Path,
        *,
        version_tag: str = "v1",
        old_doc_id: str | None = None,
        ocr_backend: str = "mock",
        extract_kg: bool = True,
        index_rag: bool = True,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            ocr = build_ocr_adapter(ocr_backend, allow_fallback=True)
            ext = extract_pdf_document(p, ocr_adapter=ocr, cache_dir=self.cache_dir)
            return self.ingest_text(
                ext["markdown"],
                source_name=p.name,
                doc_type="pdf",
                title=ext["title"],
                version_tag=version_tag,
                sha256=ext["sha256"],
                page_count=ext["page_count"],
                low_text_pages=ext["low_text_pages"],
                old_doc_id=old_doc_id,
                extract_kg=extract_kg,
                index_rag=index_rag,
                extra_metadata={
                    **(extra_metadata or {}),
                    "ocr_backend": ext["ocr_backend"],
                    "image_count": ext["image_count"],
                    "cache_hit": ext["cache_hit"],
                },
            )
        text = p.read_text(encoding="utf-8", errors="replace")
        doc_type = "markdown" if suffix in {".md", ".markdown"} else "text"
        return self.ingest_text(
            text,
            source_name=p.name,
            doc_type=doc_type,
            title=p.stem,
            version_tag=version_tag,
            old_doc_id=old_doc_id,
            extract_kg=extract_kg,
            index_rag=index_rag,
            extra_metadata=extra_metadata,
        )

    def ingest_text(
        self,
        text: str,
        *,
        source_name: str,
        doc_type: str = "markdown",
        title: str | None = None,
        version_tag: str = "v1",
        sha256: str | None = None,
        page_count: int | None = None,
        low_text_pages: list[int] | None = None,
        old_doc_id: str | None = None,
        extract_kg: bool = True,
        index_rag: bool = True,
        use_llm_kg: bool = False,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc_id = self._stable_doc_id(source_name, version_tag)
        digest = sha256 or compute_sha256_bytes(text.encode("utf-8"))
        clean_res = clean_document_text(text)
        cleaned_md = clean_res["cleaned_text"]
        stats = clean_res["stats"]
        front_meta, _ = parse_frontmatter(cleaned_md)
        doc_title = title or str(front_meta.get("title") or Path(source_name).stem)
        merged_meta = {**front_meta, **(extra_metadata or {}), "version_tag": version_tag, "doc_id": doc_id}

        doc = self.db.upsert_document(
            doc_id=doc_id,
            source_name=source_name,
            doc_type=doc_type,
            title=doc_title,
            version_tag=version_tag,
            sha256=digest,
            page_count=int(page_count or stats["page_count"] or 1),
            chars_total=len(text),
            low_text_pages=list(low_text_pages or []),
            raw_text=text,
            cleaned_markdown=cleaned_md,
            clean_stats=stats,
            metadata=merged_meta,
        )

        # Auto-compute diff if old_doc_id specified or a prior version exists
        diff_record: dict[str, Any] | None = None
        if old_doc_id:
            diff_record = self.diff_docs(old_doc_id, doc_id)
        else:
            prev = self.db.find_latest_document_by_source(source_name, exclude_doc_id=doc_id)
            if prev:
                diff_record = self.diff_docs(prev["doc_id"], doc_id)

        chunks_indexed = 0
        if index_rag:
            chunks = chunk_markdown(
                cleaned_md,
                doc_id=doc_id,
                source=source_name,
                extra_metadata=merged_meta,
            )
            payload = [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "title": c.title,
                    "section": c.section,
                    "text": c.text,
                    "metadata": c.metadata,
                    "tokens": tokenize_bilingual_rag(f"{c.title} {c.section} {c.text}")[:120],
                }
                for c in chunks
            ]
            chunks_indexed = self.db.replace_document_chunks(doc_id, payload)
            self.rag.upsert_doc_chunks(doc_id, chunks)

        triples: list[dict[str, Any]] = []
        if extract_kg:
            triples = self.extract_kg_for_doc(doc_id, use_llm=use_llm_kg)

        return {
            "doc_id": doc_id,
            "source_name": source_name,
            "doc_type": doc_type,
            "title": doc_title,
            "version_tag": version_tag,
            "sha256": digest,
            "page_count": doc["page_count"],
            "low_text_pages": doc["low_text_pages"],
            "clean_stats": stats,
            "chunks_indexed": chunks_indexed,
            "triples_extracted": len(triples),
            "triples": triples,
            "diff": diff_record,
        }

    def diff_docs(self, old_doc_id: str, new_doc_id: str) -> dict[str, Any]:
        old_doc = self.db.get_document(old_doc_id)
        new_doc = self.db.get_document(new_doc_id)
        if not old_doc or not new_doc:
            raise KeyError(f"Cannot diff missing doc(s): {old_doc_id}, {new_doc_id}")
        old_lbl = f"{old_doc['source_name']}@{old_doc['version_tag']}"
        new_lbl = f"{new_doc['source_name']}@{new_doc['version_tag']}"
        report = compute_diff_report(
            old_doc["cleaned_markdown"], new_doc["cleaned_markdown"], old_lbl, new_lbl
        )
        return self.db.save_diff(
            old_doc_id=old_doc_id,
            new_doc_id=new_doc_id,
            old_label=old_lbl,
            new_label=new_lbl,
            added_lines=report["added_lines"],
            removed_lines=report["removed_lines"],
            unchanged_lines=report["unchanged_lines"],
            hunks_count=report["hunks_count"],
            similarity_ratio=report["similarity_ratio"],
            unified_diff=report["unified_diff"],
            summary_markdown=report["summary_markdown"],
            stats={
                "added_samples": report["added_samples"],
                "removed_samples": report["removed_samples"],
            },
        )

    def extract_kg_for_doc(self, doc_id: str, *, use_llm: bool = False) -> list[dict[str, Any]]:
        doc = self.db.get_document(doc_id)
        if not doc:
            raise KeyError(f"Document not found: {doc_id}")
        text = doc["cleaned_markdown"]
        triples: list[dict[str, Any]] = []
        if use_llm and self.gateway is not None and self.gateway.default_provider != "local_deterministic":
            resp = self.gateway.complete(
                f"从以下文档抽取 JSON 三元组数组 {{\"triples\": [{{\"subject\":\"\",\"predicate\":\"\",\"object\":\"\",\"source_page\":1}}]}}：\n\n{text[:6000]}",
                system="只输出严格 JSON 对象，不要附加解释。",
                component="knowledge",
                action="kg_extract_llm",
            )
            fence = _JSON_FENCE_RE.search(resp.text)
            cand = fence.group(1).strip() if fence else resp.text.strip()
            try:
                parsed = json.loads(cand)
                items = parsed.get("triples", parsed) if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, dict) and it.get("subject") and it.get("predicate") and it.get("object"):
                            triples.append(
                                {
                                    "subject": str(it["subject"]).strip(),
                                    "subject_type": str(it.get("subject_type") or infer_entity_type(str(it["subject"]))),
                                    "predicate": str(it["predicate"]).upper().replace(" ", "_"),
                                    "object": str(it["object"]).strip(),
                                    "object_type": str(it.get("object_type") or infer_entity_type(str(it["object"]))),
                                    "confidence": float(it.get("confidence", 0.85)),
                                    "source_page": it.get("source_page"),
                                    "evidence": str(it.get("evidence", ""))[:160],
                                    "extractor": f"gateway:{resp.provider}",
                                }
                            )
            except (json.JSONDecodeError, ValueError, TypeError):
                triples = []

        if not triples:
            triples = extract_triples_rule(text)
        self.db.upsert_triples(doc_id, triples)
        return triples

    def export_kg(self, out_dir: str | Path, *, doc_id: str | None = None) -> dict[str, str]:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        triples = self.db.list_triples(doc_id=doc_id, limit=1000)
        jsonl_p = export_triples_jsonl(triples, target / "triples.jsonl")
        graphml_p = target / "triples.graphml"
        graphml_p.write_text(render_triples_graphml(triples), encoding="utf-8")
        cypher_p = target / "triples.cypher"
        cypher_p.write_text(render_triples_cypher(triples, "triples.jsonl"), encoding="utf-8")
        return {
            "count": str(len(triples)),
            "jsonl": str(jsonl_p),
            "graphml": str(graphml_p),
            "cypher": str(cypher_p),
        }

    def seed_policies_dir(self, policies_dir: str | Path) -> int:
        root = Path(policies_dir)
        if not root.exists():
            return 0
        total_chunks = 0
        for md_path in sorted(root.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            res = self.ingest_text(
                text,
                source_name=md_path.name,
                doc_type="policy",
                version_tag="policy-v1",
                extract_kg=True,
                index_rag=True,
            )
            total_chunks += int(res["chunks_indexed"])
        return total_chunks

    def query(
        self,
        question: str,
        *,
        top_k: int = 4,
        metadata_filter: dict[str, Any] | None = None,
        include_kg: bool = True,
    ) -> dict[str, Any]:
        """Hybrid BM25+TF-IDF search returning cited chunks AND matched KG triples."""
        hits = self.rag.search(question, top_k=top_k, metadata_filter=metadata_filter)
        kg_matches: list[dict[str, Any]] = []
        if include_kg:
            terms = [t for t in _EN_TOKEN_RE.findall(question) if len(t) >= 2]
            terms += [r for r in _ZH_RUN_RE.findall(question) if len(r) >= 2]
            for h in hits[:2]:
                terms.extend(t for t in _EN_TOKEN_RE.findall(h.chunk.text[:200]) if len(t) >= 3)
            dedup_terms: list[str] = []
            seen: set[str] = set()
            for t in terms:
                low = t.lower()
                if low not in seen and low not in _EN_STOPWORDS:
                    seen.add(low)
                    dedup_terms.append(t)
            if dedup_terms:
                kg_matches = self.db.list_triples(search_terms=dedup_terms[:10], limit=12)
        return {
            "query": question,
            "citations": [h.to_dict() for h in hits],
            "kg_triples": kg_matches,
            "rag_stats": self.rag.stats(),
        }
