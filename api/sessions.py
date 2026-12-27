"""工作台会话目录及按轮次保存的只读流程记录。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import RLock
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memory.file_history import FileChatMessageHistory, atomic_json, session_paths


class SessionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: str | None = Field(None, max_length=80)
    pinned: bool | None = None
    archived: bool | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("对话名称不能为空")
        return value.strip() if value else value


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("不是对象")
        return data
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"无法读取会话附加文件 {path.name}，请检查文件权限及格式") from exc


def _fingerprint(message: dict) -> str:
    return hashlib.sha256(message["content"].encode("utf-8")).hexdigest()


class SessionStore:
    """回收站只改变本地目录索引，不移动或删除原始问答与旧版存档。"""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.root = Path(directory)
        self.index = self.root / ".memory_v2" / "workbench.json"
        self.guard = RLock()

    def history(self, session_id: str) -> FileChatMessageHistory:
        if not session_id.startswith("chat_"):
            raise ValueError("会话ID前缀不合法")
        return FileChatMessageHistory(session_id, self.directory)

    def exists(self, session_id: str, *, include_archived: bool = False) -> bool:
        history = self.history(session_id)
        if not (history.legacy_path.is_file() or history.archive_path.is_file()):
            return False
        return include_archived or not _read_json(self.index).get(session_id, {}).get("archived")

    def create(self) -> dict:
        session_id = f"chat_{uuid4().hex[:12]}"
        self.history(session_id).add_messages([])
        return {"id": session_id, "title": "新对话", "message_count": 0}

    def update(self, session_id: str, changes: SessionUpdate) -> None:
        with self.guard:
            values = _read_json(self.index)
            values.setdefault(session_id, {}).update(changes.model_dump(exclude_none=True))
            atomic_json(self.index, values)

    def _trace_dir(self, session_id: str) -> Path:
        _, archive = session_paths(self.directory, session_id)
        return archive.parent / "traces" / archive.stem

    def save_trace(self, session_id: str, query: str, answer: str, report: dict) -> None:
        rows = self.messages(session_id, with_traces=False)
        # 模型异常、外部存档变动或未实际落盘时，不能把流程挂在前一轮回答上。
        if rows[-2:] != [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]:
            raise RuntimeError("最新问答与流程不匹配，未保存流程")
        atomic_json(self._trace_dir(session_id) / f"{len(rows)-1}.json",
                    {"answer": _fingerprint(rows[-1]), "question": _fingerprint(rows[-2]), "trace": report})

    def messages(self, session_id: str, *, with_traces: bool = True) -> list[dict]:
        rows = [{"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
                for m in self.history(session_id).messages if m.type in {"human", "ai"}]
        if not with_traces:
            return rows
        folder = self._trace_dir(session_id)
        if folder.is_dir():
            for i, row in enumerate(rows):
                if not i or row["role"] != "assistant":
                    continue
                try:
                    saved = _read_json(folder / f"{i}.json")
                    if (saved.get("answer") == _fingerprint(row)
                            and saved.get("question") == _fingerprint(rows[i-1])
                            and isinstance(saved.get("trace"), dict)):
                        row["trace"] = saved["trace"]
                except RuntimeError as exc:
                    row["error"] = str(exc)
        return rows

    def sessions(self, archived: bool = False) -> list[dict]:
        paths = {p.name: p for p in self.root.glob("chat_*") if p.is_file()}
        paths.update({p.stem: p for p in self.index.parent.glob("chat_*.json") if p.is_file()})
        legacy, metadata = _read_json(self.root / ".session_meta.json"), _read_json(self.index)
        rows = []
        for key in paths:
            info = {**legacy.get(key, {}), **metadata.get(key, {})}
            if bool(info.get("archived")) != archived:
                continue
            messages = self.messages(key, with_traces=False)
            title = info.get("title") or next((m["content"].strip()[:28] for m in messages
                                               if m["role"] == "user"), "新对话")
            rows.append({"id": key, "title": title, "message_count": len(messages),
                         "pinned": bool(info.get("pinned"))})
        return sorted(rows, key=lambda row: (not row["pinned"], -paths[row["id"]].stat().st_mtime))
