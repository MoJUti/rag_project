"""工作台按已保存的异常目标分批复核，保留之前各批的判断及原文。"""

from __future__ import annotations

import re
from pathlib import Path

from generation.evidence import location_label
from ingestion.document_model import IssueSeverity, ParseIssue, ParsedDocument
from ingestion.parsers.native_extractors import extract_native_snapshot
from ingestion.parsers.quality_gate import DocumentQualityGate
from ingestion.parsers.qwen_fallback import QwenDocumentReviewer
from ingestion.parsers.review_models import ReviewTarget


REVIEW_CODE = "DOCUMENT_REVIEW_TARGETS"


def _review_data(doc: ParsedDocument) -> tuple[list[dict], dict[str, dict]]:
    data = next((issue.details for issue in doc.issues if issue.code == REVIEW_CODE), {})
    return data.get("targets", []), {f["target_id"]: f for f in data.get("findings", [])}


def _status(target: dict, findings: dict[str, dict]) -> str:
    finding = findings.get(target["target_id"], {})
    if not target.get("requires_vision"):
        return "deterministic_repair_required"
    if finding.get("status") == "unreviewed":
        return "render_unavailable" if "render_unavailable" in finding.get("uncertain_items", []) else "pending"
    return finding.get("status", "pending")


def target_rows(doc: ParsedDocument) -> list[dict]:
    targets, findings = _review_data(doc)
    return [{
        "locator": t["locator"], "page_number": t.get("page_number"),
        "location": location_label([{**t, "parser_locator": t["locator"]}]),
        "element_ids": t.get("element_ids", []), "anomalies": t.get("anomalies", []),
        "requires_vision": t.get("requires_vision", False), "status": _status(t, findings),
    } for t in targets]


def pending_targets(doc: ParsedDocument) -> list[ReviewTarget]:
    targets, findings = _review_data(doc)
    return [ReviewTarget.model_validate(t) for t in targets if _status(t, findings) == "pending"]


def review_document(doc: ParsedDocument, source: Path, assets: Path,
                    reviewer: QwenDocumentReviewer) -> ParsedDocument:
    targets, findings = _review_data(doc)
    batch = pending_targets(doc)[:reviewer.max_targets]
    if not batch or any(t.document_id != doc.source.document_id or t.document_format != doc.source.document_format
                        or not re.fullmatch(r"review_[a-f0-9]{24}", t.target_id) for t in batch):
        raise ValueError("复核目标不存在或与来源文件不匹配")
    # 不允许历史归档中的任意路径成为新的外发附件。
    paths = [p for p in doc.raw_artifact_paths if Path(p).resolve().is_relative_to(assets.resolve())]
    safe = doc.model_copy(update={"raw_artifact_paths": paths})
    native = extract_native_snapshot(source, doc.source.document_format)
    reviewed, results = reviewer.review(safe, source, native, assets / "review_targets", batch)
    findings.update({f.target_id: f.model_dump(mode="json") for f in results})
    remaining = sum(_status(t, findings) != "resolved" for t in targets)
    issue = ParseIssue(
        code=REVIEW_CODE, message=f"共 {len(targets)} 个异常目标，仍有 {remaining} 个待处理",
        severity=IssueSeverity.WARNING if remaining else IssueSeverity.INFO,
        retryable=bool(remaining),
        details={"targets": targets, "findings": list(findings.values()), "enable_thinking": False},
    )
    issues = [i for i in reviewed.issues if i.code != REVIEW_CODE] + [issue]
    return DocumentQualityGate().evaluate(reviewed.model_copy(update={"issues": issues}), native)
