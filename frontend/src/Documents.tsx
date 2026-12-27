import { useRef, useState } from "react";
import { request } from "./api";
import {
  docsPath,
  evaluationPath,
  errorText,
  useDocuments,
  type DocumentLink,
  type DocumentSummary,
} from "./DocumentsApi";
import { DocumentReader } from "./DocumentsReader";
import "./documents.css";

const local = [".txt", ".md", ".markdown"];
const remote = [
  ".pdf",
  ".doc",
  ".docx",
  ".ppt",
  ".pptx",
  ".xls",
  ".xlsx",
  ".htm",
  ".html",
  ".png",
  ".jpg",
  ".jpeg",
  ".jp2",
  ".webp",
  ".gif",
  ".bmp",
];
const allowed = [...local, ...remote];
const suffix = (name: string) =>
  name.slice(name.lastIndexOf(".")).toLowerCase();
const sizeLabel = (size: number) =>
  size < 1024
    ? `${size} B`
    : size < 1024 ** 2
      ? `${(size / 1024).toFixed(1)} KB`
      : `${(size / 1024 ** 2).toFixed(1)} MB`;

function fileError(file: File): string {
  if (!allowed.includes(suffix(file.name))) return "格式不支持";
  if (!file.size) return "空文件";
  if (file.size > 200 * 1024 ** 2) return "超过 200 MB";
  return "";
}

function fileStatus(doc: DocumentSummary): string {
  if (doc.state === "running") return doc.stage;
  if (doc.indexed) return "已入库";
  if (doc.status === "partial") return "需核对";
  return doc.status === "success" ? "已解析" : "解析失败";
}

function FileMark({ upload = false }: { upload?: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width={upload ? 42 : 22}
      height={upload ? 42 : 22}
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth={upload ? 1.35 : 1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M6 2.5h8l5.5 5.6V19a2.5 2.5 0 0 1-2.5 2.5H6A2 2 0 0 1 4 19.5v-15a2 2 0 0 1 2-2Z" />
      <path d="M13.5 3v5.5H19M8 13h7M8 17h5" />
      {upload && (
        <>
          <circle cx="17.5" cy="17" r="6" fill="var(--accent)" />
          <path d="M17.5 20v-6m-2.3 2.4 2.3-2.4 2.3 2.4" stroke="white" />
        </>
      )}
    </svg>
  );
}

type Selection = { file: File; problem: string };

function Library({
  open,
  evaluation,
  changeSource,
}: {
  open: (doc: DocumentLink) => void;
  evaluation: boolean;
  changeSource: (evaluation: boolean) => void;
}) {
  const { data, error, refresh } = useDocuments<DocumentSummary[]>(
    evaluation ? evaluationPath : docsPath,
  );
  const picker = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState<Selection[]>([]);
  const [consent, setConsent] = useState(false);
  const [progress, setProgress] = useState("");
  const [dragging, setDragging] = useState(false);
  const [filter, setFilter] = useState("");
  const [onlyIssues, setOnlyIssues] = useState(false);
  const busy = Boolean(progress);
  const remoteCount = pending.filter(({ file }) =>
    remote.includes(suffix(file.name)),
  ).length;
  const blocked = pending.some(({ file }) => fileError(file));
  const files = data?.filter(
    (doc) =>
      doc.filename.toLowerCase().includes(filter.trim().toLowerCase()) &&
      (!onlyIssues ||
        doc.error ||
        doc.status === "partial" ||
        doc.status === "failed" ||
        doc.state === "error"),
  );

  function select(items: FileList | null) {
    if (!items?.length || busy) return;
    setConsent(false);
    setPending(
      Array.from(items, (file) => ({ file, problem: fileError(file) })),
    );
  }

  async function upload() {
    if (!pending.length || busy || blocked || (remoteCount && !consent)) return;
    const failed: Selection[] = [];
    setConsent(false);
    // 每次只提交一个文件。遇到网络错误保留失败项，由用户决定是否重试。
    for (const [index, { file }] of pending.entries()) {
      const form = new FormData();
      form.set("file", file);
      form.set(
        "confirm_mineru",
        String(remote.includes(suffix(file.name)) && consent),
      );
      setProgress(`正在上传 ${index + 1} / ${pending.length} · ${file.name}`);
      try {
        const doc = await request<DocumentSummary>(docsPath, {
          method: "POST",
          body: form,
        });
        if (pending.length === 1) {
          open({ id: doc.id });
          return;
        }
      } catch (err) {
        failed.push({ file, problem: errorText(err) });
      }
    }
    setProgress("");
    setPending(failed);
    setFilter("");
    setOnlyIssues(false);
    refresh();
  }

  const empty = data?.length === 0 && !pending.length;
  function switchSource(next: boolean) {
    if (busy || next === evaluation) return;
    refresh();
    setConsent(false);
    setFilter("");
    setOnlyIssues(false);
    changeSource(next);
  }
  return (
    <section className="docs-library">
      <nav className="docs-tabs docs-sources" aria-label="资料来源">
        <button
          className="docs-plain"
          aria-pressed={!evaluation}
          disabled={busy}
          onClick={() => switchSource(false)}
        >
          我的上传
        </button>
        <button
          className="docs-plain"
          aria-pressed={evaluation}
          disabled={busy}
          onClick={() => switchSource(true)}
        >
          评测资料
        </button>
      </nav>
      <div hidden={evaluation}>
        <input
          ref={picker}
          hidden
          type="file"
          aria-label="选择文档"
          multiple
          accept={allowed.join(",")}
          disabled={busy}
          onChange={(event) => {
            select(event.currentTarget.files);
            event.currentTarget.value = "";
          }}
        />
        <div
          className={`docs-drop ${empty ? "empty" : ""} ${dragging ? "drag" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={(event) => {
            if (
              !event.currentTarget.contains(event.relatedTarget as Node | null)
            )
              setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            select(event.dataTransfer.files);
          }}
        >
          <FileMark upload />
          <div>
            <h1>{dragging ? "松开添加文档" : "拖入文档，或从本机选择"}</h1>
            <p>
              TXT、Markdown 在本地解析。PDF、Office、HTML 和图片需确认后交给
              MinerU。单份最多 200 MB。
            </p>
          </div>
          <button
            className="docs-primary"
            onClick={() => picker.current?.click()}
            disabled={busy}
          >
            {pending.length ? "重新选择" : "选择文件"}
          </button>
        </div>
        {pending.length > 0 && (
          <section className="docs-pending" aria-label="待上传文档">
            <ul>
              {pending.map(({ file, problem }, i) => (
                <li key={i}>
                  <span>
                    {file.name}{" "}
                    {problem && <strong role="alert">{problem}</strong>}
                  </span>
                  <small>
                    {sizeLabel(file.size)} ·{" "}
                    {local.includes(suffix(file.name))
                      ? "本地"
                      : remote.includes(suffix(file.name))
                        ? "MinerU"
                        : "不支持"}
                  </small>
                  <button
                    className="docs-plain"
                    disabled={busy}
                    aria-label={`移除 ${file.name}`}
                    onClick={() => {
                      setConsent(false);
                      setPending(pending.filter((_, index) => index !== i));
                    }}
                  >
                    移除
                  </button>
                </li>
              ))}
            </ul>
            {remoteCount > 0 && (
              <label className="docs-consent">
                <input
                  type="checkbox"
                  checked={consent}
                  disabled={busy}
                  onChange={(e) => setConsent(e.target.checked)}
                />
                同意把标为 MinerU 的 {remoteCount} 份原文件发送给 MinerU
                解析，可能消耗平台额度。
              </label>
            )}
            <div className="docs-actions">
              <span role="status">
                {progress || "解析完成后可预览，确认入库前不生成向量。"}
              </span>
              <button
                className="docs-secondary"
                onClick={() => setPending([])}
                disabled={busy}
              >
                取消
              </button>
              <button
                className="docs-primary"
                disabled={busy || blocked || (remoteCount > 0 && !consent)}
                onClick={upload}
              >
                开始解析
              </button>
            </div>
          </section>
        )}
      </div>
      {evaluation && (
        <p className="docs-readonly">
          只读资料，可查看原件、解析结果和切块预览。
        </p>
      )}
      {error && (
        <p className="docs-alert" role="alert">
          文档列表加载失败，{error}{" "}
          <button className="docs-plain" onClick={refresh}>
            重新加载
          </button>
        </p>
      )}
      {!data && !error && <p role="status">正在读取文档…</p>}
      {evaluation && data?.length === 0 && (
        <p role="status">本机暂无已解析的评测资料。</p>
      )}
      {data && data.length > 0 && (
        <section aria-label={evaluation ? "评测文档" : "上传记录"}>
          <div className="docs-filter">
            <h2>{evaluation ? `评测文档（${data.length}）` : "已上传文档"}</h2>
            <input
              type="search"
              aria-label="按文件名查找"
              placeholder="查找文件名"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
            <button
              className="docs-secondary"
              aria-pressed={onlyIssues}
              onClick={() => setOnlyIssues(!onlyIssues)}
            >
              仅看异常
            </button>
          </div>
          <div className="docs-rows">
            {files?.map((doc) => (
              <button
                key={doc.id}
                disabled={busy}
                className="docs-file"
                onClick={() => open({ id: doc.id, readonly: evaluation })}
              >
                <FileMark />
                <span className="docs-filename">
                  {doc.filename}
                  <small>
                    {sizeLabel(doc.size_bytes)} ·{" "}
                    {doc.route === "local_text"
                      ? "本地解析"
                      : doc.route === "mineru_html"
                        ? "MinerU HTML"
                        : "MinerU"}
                  </small>
                </span>
                <span
                  className="docs-badge"
                  data-status={doc.status ?? doc.state}
                >
                  {fileStatus(doc)}
                </span>
                <svg
                  aria-hidden="true"
                  width="16"
                  height="16"
                  viewBox="0 0 16 16"
                >
                  <path
                    d="m6 3 5 5-5 5"
                    stroke="currentColor"
                    fill="none"
                    strokeWidth="1.5"
                  />
                </svg>
              </button>
            ))}
            {!files?.length && <p>没有符合条件的文档。</p>}
          </div>
        </section>
      )}
    </section>
  );
}

export function Documents({
  onMenu,
  initialDocument,
}: {
  onMenu: () => void;
  initialDocument?: DocumentLink;
}) {
  const [current, setCurrent] = useState(initialDocument);
  const [evaluation, setEvaluation] = useState(!!initialDocument?.readonly);
  return (
    <main className="docs">
      <header className="topbar">
        <div className="docs-path">
          <button
            className="docs-menu docs-plain"
            aria-label="打开侧栏"
            onClick={onMenu}
          >
            <svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18">
              <path
                d="M2 4h14M2 9h14M2 14h14"
                stroke="currentColor"
                strokeWidth="1.6"
              />
            </svg>
          </button>
          <span className="breadcrumb">工作空间 /</span> 文档管理
        </div>
        {current && (
          <button
            className="docs-secondary"
            onClick={() => setCurrent(undefined)}
          >
            返回文档列表
          </button>
        )}
      </header>
      <div className="docs-scroll" key={current?.id ?? "library"}>
        {current ? (
          <DocumentReader link={current} />
        ) : (
          <Library
            open={setCurrent}
            evaluation={evaluation}
            changeSource={setEvaluation}
          />
        )}
      </div>
    </main>
  );
}
