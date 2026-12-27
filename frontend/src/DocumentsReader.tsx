import { useEffect, useRef, useState } from "react";
import { DocumentsChunks } from "./DocumentsChunks";
import {
  errorText,
  filePath,
  postDocument,
  useDocuments,
  type DocumentLink,
  type ParsedFile,
  type ReviewTarget,
  type TextElement,
} from "./DocumentsApi";

const labels: Record<string, string> = {
  nonempty_content: "正文非空",
  critical_numeric_recall: "原生数字覆盖",
  page_coverage: "页覆盖",
  slide_coverage: "幻灯片覆盖",
  empty_unit: "内容为空",
  low_text_coverage: "文本覆盖不足",
  missing_text: "文字缺失",
  missing_numeric_fact: "数字缺失",
  table_structure: "表格结构",
  formula_structure: "公式结构",
  visual_semantics: "图像内容",
  reading_order: "阅读顺序",
  pending: "待复核",
  resolved: "已修复",
  unresolved: "未解决",
  uncertain: "待确认",
  render_unavailable: "无法提取图像",
  deterministic_repair_required: "需核对原文",
  success: "检查通过",
  partial: "需核对",
  failed: "检查未通过",
  title: "标题",
  heading: "小标题",
  paragraph: "正文",
  table: "表格",
  figure: "图像",
  formula: "公式",
  list: "列表",
  list_item: "列表项",
  quote: "引用",
  code: "代码",
  header: "页眉",
  footer: "页脚",
  page_break: "分页",
  unknown: "其他",
  document: "文档",
};
const label = (key: string) => labels[key] ?? key;
const percent = (score: number) => `${Number((score * 100).toFixed(2))}%`;
const targetName = (t: ReviewTarget) =>
  t.location || (t.page_number ? `页 ${t.page_number}` : t.locator);

function findEvidence(elements: TextElement[], link: DocumentLink) {
  const fields = Object.entries(link.source ?? {}).filter(
    ([key, val]) => key !== "bbox" && val != null && typeof val !== "object",
  );
  if (fields.length) {
    const match = elements.findIndex((el) =>
      fields.every(([k, v]) => el.source_location?.[k] === v),
    );
    if (match >= 0) return match;
  }
  return elements.findIndex(
    (el) => !!link.location && el.location === link.location,
  );
}

function Source({ file, page }: { file: ParsedFile; page?: number }) {
  const [url, setUrl] = useState("");
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const path = filePath(file.id, file.readonly) + "/source";
  const mode = file.format;
  const nativeText = file.route === "local_text";
  const preview = nativeText || mode === "image" || mode === "pdf";
  useEffect(() => {
    if (!preview || !file.source_available) return;
    const controller = new AbortController();
    let objectUrl = "";
    async function read() {
      try {
        const response = await fetch(path, { signal: controller.signal });
        if (!response.ok) throw new Error(`原件读取失败（${response.status}）`);
        const bytes = await response.arrayBuffer();
        if (controller.signal.aborted) return;
        if (nativeText) {
          try {
            setText(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
          } catch {
            setText(new TextDecoder("gb18030").decode(bytes));
          }
          return;
        }
        // 只对本地二进制图片和 PDF 创建预览，HTML 与 Office 文件一律下载。
        const type =
          mode === "pdf" ? "application/pdf" : "application/octet-stream";
        objectUrl = URL.createObjectURL(new Blob([bytes], { type }));
        setUrl(objectUrl);
      } catch (err) {
        if (!controller.signal.aborted) setError(errorText(err));
      }
    }
    void read();
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [nativeText, path, mode, preview, file.source_available]);
  if (!file.source_available)
    return <p>当前资料仅保留解析结果，未找到原件。</p>;
  if (!preview)
    return <p>此格式可在「解析正文」中阅读，也可下载原件后在本地打开。</p>;
  if (error) return <p role="alert">{error}，请下载原件查看。</p>;
  if (text) return <pre>{text}</pre>;
  if (!url) return <p role="status">正在读取原件…</p>;
  if (mode === "pdf")
    return <iframe title="PDF 原件" src={page ? url + "#page=" + page : url} />;
  return (
    <img
      src={url}
      alt={file.filename}
      onError={() => setError("浏览器无法显示此图片")}
    />
  );
}

function Quality({
  file,
  onLocate,
  refresh,
}: {
  file: ParsedFile;
  onLocate: (target: ReviewTarget) => void;
  refresh: () => void;
}) {
  const [confirmed, setConfirmed] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [error, setError] = useState("");
  const pending = file.targets.filter(
    (t) => t.requires_vision && t.status === "pending",
  );
  async function review() {
    if (!confirmed || reviewing) return;
    setConfirmed(false);
    setReviewing(true);
    try {
      await postDocument(filePath(file.id) + "/review", { confirm_qwen: true });
      refresh();
    } catch (err) {
      setError(errorText(err));
      setReviewing(false);
    }
  }
  return (
    <aside className="docs-quality" aria-label="解析质量">
      <h2>
        解析质量{" "}
        <span className="docs-badge" data-status={file.status}>
          {file.status && label(file.status)}
        </span>
      </h2>
      <dl>
        {file.metrics.map((item) => (
          <div key={item.name}>
            <dt>{label(item.name)}</dt>
            <dd>
              {!item.passed && "未通过 · "}
              {percent(item.score)}
            </dd>
          </div>
        ))}
      </dl>
      {file.issues.map((issue, i) => (
        <p className="docs-alert" key={i}>
          {issue.message}
        </p>
      ))}
      {file.targets.length > 0 && (
        <>
          <h3>定位问题</h3>
          <div className="docs-targets">
            {file.targets.map((target, i) => (
              <button
                className="docs-target"
                key={i}
                onClick={() => onLocate(target)}
              >
                <span>{targetName(target)}</span>{" "}
                <small>{label(target.status)}</small>
                <span>{target.anomalies.map(label).join("、")}</span>
              </button>
            ))}
          </div>
        </>
      )}
      {!file.readonly && file.can_review && pending.length > 0 && (
        <div className="docs-review">
          <h3>千问复核</h3>
          <p>{pending.slice(0, 8).map(targetName).join("、")}</p>
          <label className="docs-consent">
            <input
              type="checkbox"
              checked={confirmed}
              disabled={reviewing}
              onChange={(e) => setConfirmed(e.target.checked)}
            />
            同意仅将上列问题区域的图像和核对线索发送给千问，可能产生费用。
          </label>
          <button
            className="docs-primary"
            disabled={!confirmed || reviewing}
            onClick={review}
          >
            {reviewing ? "正在提交…" : "确认复核"}
          </button>
          {error && (
            <p role="alert" className="docs-alert">
              复核请求失败，{error}
            </p>
          )}
        </div>
      )}
    </aside>
  );
}

const pageSize = 40;
function ParsedText({ file, focus }: { file: ParsedFile; focus: number }) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(Math.floor(Math.max(0, focus) / pageSize));
  const section = useRef<HTMLDivElement>(null);
  const selected = useRef<HTMLElement>(null);
  const normalized = query.trim().toLowerCase();
  const elements = normalized
    ? file.elements.filter((el) =>
        (el.location + " " + el.text).toLowerCase().includes(normalized),
      )
    : file.elements;
  const starting = page * pageSize;
  const count = Math.ceil(elements.length / pageSize);
  useEffect(() => {
    // 定位只滚动阅读窗，保留顶部操作区和侧栏。
    const area = section.current;
    if (area)
      area.scrollTop = normalized ? 0 : (selected.current?.offsetTop ?? 0);
  }, [page, normalized, focus]);
  return (
    <>
      <div className="docs-find">
        <input
          type="search"
          aria-label="查找正文或位置"
          placeholder="查找正文或位置"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setPage(0);
          }}
        />
        <span>{elements.length} 个元素</span>
        {count > 1 && (
          <>
            <button
              className="docs-secondary"
              disabled={!page}
              onClick={() => setPage(page - 1)}
            >
              上一组
            </button>
            <span>
              {page + 1} / {count}
            </span>
            <button
              className="docs-secondary"
              disabled={page + 1 >= count}
              onClick={() => setPage(page + 1)}
            >
              下一组
            </button>
          </>
        )}
      </div>
      <div ref={section} className="docs-text" aria-label="解析内容">
        {elements.slice(starting, starting + pageSize).map((el, i) => {
          const active = !normalized && starting + i === focus;
          return (
            <article
              key={el.id}
              data-selected={active}
              ref={active ? selected : null}
            >
              <small>
                {label(el.type)} · {el.location}
              </small>
              <pre>{el.text || "此元素没有提取到文字。"}</pre>
            </article>
          );
        })}
        {!elements.length && (
          <p>{normalized ? "没有找到匹配内容。" : "暂时没有可读正文。"}</p>
        )}
      </div>
    </>
  );
}

function Reader({
  file,
  link,
  refresh,
  onIndexed,
}: {
  file: ParsedFile;
  link: DocumentLink;
  refresh: () => void;
  onIndexed: () => void;
}) {
  const [tab, setTab] = useState("解析正文");
  const [showChunks, setShowChunks] = useState(false);
  const [writing, setWriting] = useState(false);
  const [focus, setFocus] = useState(() => findEvidence(file.elements, link));
  const [page, setPage] = useState<number | undefined>(
    typeof link.source?.page_number === "number"
      ? link.source.page_number
      : undefined,
  );
  const [note, setNote] = useState(
    (link.location || link.source) && focus < 0
      ? "未找到精确引用位置，可查找正文或查看原件。"
      : "",
  );
  const [focusKey, setFocusKey] = useState(0);
  function locate(idsList: string[], target?: ReviewTarget) {
    const ids = new Set(idsList);
    let index = file.elements.findIndex((el) => ids.has(el.id));
    if (index < 0 && target)
      index = file.elements.findIndex(
        (el) =>
          (target.page_number != null &&
            el.source_location?.page_number === target.page_number) ||
          (!!target.location && el.location === target.location),
      );
    setFocus(index);
    const page =
      target?.page_number ?? file.elements[index]?.source_location?.page_number;
    setPage(typeof page === "number" ? page : undefined);
    setNote(
      index < 0
        ? `${target ? targetName(target) : "该切块"}未找到对应正文，请核对原件。`
        : "",
    );
    setTab(index < 0 && file.source_available ? "原件" : "解析正文");
    setFocusKey((key) => key + 1);
  }
  return (
    <>
      <header className="docs-file-heading">
        <div>
          <h1>{file.filename}</h1>
          <div>
            {file.route === "local_text"
              ? "本地解析"
              : file.route === "mineru_html"
                ? "MinerU HTML"
                : "MinerU"}{" "}
            ·{" "}
            {file.readonly ? "只读资料" : file.indexed ? "已入库" : "尚未入库"}
          </div>
        </div>
        {file.source_available && (
          <a
            className="docs-secondary"
            href={filePath(file.id, file.readonly) + "/source"}
            download={file.filename}
          >
            下载原件
          </a>
        )}
      </header>
      {file.error && (
        <p role="alert" className="docs-alert">
          {file.error}
        </p>
      )}
      <div className="docs-tabs">
        {["解析正文", "原件", "切块预览"].map((name) => (
          <button
            key={name}
            className="docs-plain"
            aria-pressed={tab === name}
            disabled={writing}
            onClick={() => {
              if (name === "切块预览") setShowChunks(true);
              setTab(name);
            }}
          >
            {name}
          </button>
        ))}
      </div>
      {showChunks && (
        <div hidden={tab !== "切块预览"}>
          <DocumentsChunks
            file={file}
            onLocate={(ids) => {
              if (!writing) locate(ids);
            }}
            onIndexed={onIndexed}
            onBusy={setWriting}
          />
        </div>
      )}
      {tab !== "切块预览" && (
        <div className="docs-layout">
          <section className="docs-reading">
            {note && (
              <p role="status" className="docs-alert">
                {note}
              </p>
            )}
            {tab === "原件" ? (
              <Source file={file} page={page} />
            ) : (
              <ParsedText key={focusKey} file={file} focus={focus} />
            )}
          </section>
          <Quality
            file={file}
            onLocate={(target) => locate(target.element_ids, target)}
            refresh={refresh}
          />
        </div>
      )}
    </>
  );
}

export function DocumentReader({ link }: { link: DocumentLink }) {
  const [saved, setSaved] = useState(false);
  const {
    data: file,
    error,
    refresh,
  } = useDocuments<ParsedFile>(filePath(link.id, link.readonly));
  if (error)
    return (
      <p role="alert" className="docs-alert">
        文档加载失败，{error}{" "}
        <button className="docs-plain" onClick={refresh}>
          重新加载
        </button>
      </p>
    );
  if (!file) return <p role="status">正在加载文档…</p>;
  if (file.state === "error")
    return (
      <p role="alert" className="docs-alert">
        {file.filename} · {file.error || file.stage}
      </p>
    );
  if (file.state === "running")
    return (
      <section className="docs-progress" role="status">
        <h1>{file.filename}</h1>
        <progress aria-label="文档处理进度" />
        <p>{file.stage}</p>
      </section>
    );
  return (
    <>
      {saved && file.indexed && (
        <p className="docs-alert" role="status">
          入库完成，可在知识库问答中检索此文档。
        </p>
      )}
      <Reader
        file={file}
        link={link}
        refresh={refresh}
        onIndexed={() => {
          setSaved(true);
          refresh();
        }}
      />
    </>
  );
}
