import { useEffect, useState } from "react";
import { request } from "./api";
import {
  errorText,
  filePath,
  postDocument,
  type ParsedFile,
} from "./DocumentsApi";
import "./DocumentsChunks.css";

const strategies = {
  structure_aware_v1: "结构感知",
  fixed_token_v1: "固定 Token",
  legal_article_v1: "法律条文",
};
const chunkLabels: Record<string, string> = {
  text: "正文",
  table: "表格",
  figure: "图片",
  formula: "公式",
};
const fields = {
  target_tokens: ["目标 Token", 600, 64, 4096],
  max_tokens: ["最大 Token", 800, 96, 8192],
  overlap_tokens: ["重叠 Token", 80, 0, 1024],
  table_rows_per_chunk: ["每块表格行数", 20, 1, 500],
} as const;
type Strategy = keyof typeof strategies;
type Field = keyof typeof fields;
type Settings = Record<Field, number>;
const fieldsList = Object.keys(fields) as Field[];
const strategyFields: Record<Strategy, Field[]> = {
  structure_aware_v1: fieldsList,
  fixed_token_v1: ["max_tokens", "overlap_tokens"],
  legal_article_v1: ["max_tokens"],
};
const defaults = Object.fromEntries(
  fieldsList.map((key) => [key, fields[key][1]]),
) as Settings;

interface ChunkPreview {
  strategy: Strategy;
  config: Settings;
  config_hash: string;
  preview_id: string;
  recommended: Strategy;
  total_tokens: number;
  warnings: string[];
  index: {
    backend: string;
    model: string;
    dimensions: number;
    collection: string;
  };
  chunks: {
    id: string;
    text: string;
    type: string;
    token_count: number;
    section_path: string[];
    locations: string[];
    element_ids: string[];
  }[];
}

function invalidSetting(config: Settings): string {
  for (const key of fieldsList) {
    const [label, , min, max] = fields[key];
    if (
      !Number.isInteger(config[key]) ||
      config[key] < min ||
      config[key] > max
    )
      return `${label} 需填写 ${min} 到 ${max} 之间的整数。`;
  }
  if (config.target_tokens > config.max_tokens)
    return "目标 Token 不能超过最大 Token。";
  if (config.overlap_tokens >= config.max_tokens)
    return "重叠 Token 必须小于最大 Token。";
  return "";
}

function ChunkList({
  preview,
  onLocate,
}: {
  preview: ChunkPreview;
  onLocate: (ids: string[]) => void;
}) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const needle = query.trim().toLowerCase();
  const rows = preview.chunks
    .map((chunk, index) => ({ chunk, index }))
    .filter(
      ({ chunk }) =>
        !needle ||
        [chunk.text, ...chunk.locations, ...chunk.section_path].some((text) =>
          text.toLowerCase().includes(needle),
        ),
    );
  const pages = Math.ceil(rows.length / 10);
  return (
    <section className="docs-reading">
      <div className="docs-find">
        <input
          type="search"
          aria-label="查找切块"
          placeholder="查找正文、章节或位置"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setPage(0);
          }}
        />
        <span>
          {needle
            ? `匹配 ${rows.length} 块`
            : `${rows.length} 块 · ${preview.total_tokens.toLocaleString("zh-CN")} Token`}
        </span>
        {pages > 1 && (
          <>
            <button
              className="docs-secondary"
              disabled={!page}
              onClick={() => setPage(page - 1)}
            >
              上一组
            </button>
            <span>
              {page + 1} / {pages}
            </span>
            <button
              className="docs-secondary"
              disabled={page + 1 === pages}
              onClick={() => setPage(page + 1)}
            >
              下一组
            </button>
          </>
        )}
      </div>
      {preview.warnings.map((warning, i) => (
        <p key={i} className="docs-alert">
          {warning}
        </p>
      ))}
      <div
        className="docs-text"
        aria-label="切块内容"
        key={page + "-" + needle}
      >
        {rows.slice(page * 10, page * 10 + 10).map(({ chunk, index }) => (
          <article className="docs-chunk" key={chunk.id}>
            <div>
              <b>第 {index + 1} 块</b>
              <small>
                {chunkLabels[chunk.type] ?? chunk.type} · {chunk.token_count}{" "}
                Token
              </small>
              {chunk.element_ids.length > 0 && (
                <button
                  className="docs-plain"
                  onClick={() => onLocate(chunk.element_ids)}
                >
                  定位原文
                </button>
              )}
            </div>
            {chunk.section_path.length > 0 && (
              <small>{chunk.section_path.join(" / ")}</small>
            )}
            <pre>{chunk.text}</pre>
            <details>
              <summary>
                {chunk.locations[0] || "无精确位置"}
                {chunk.locations.length > 1 &&
                  ` 等 ${chunk.locations.length} 处`}
              </summary>
              <div>{chunk.locations.join("；")}</div>
              <div>块 ID · {chunk.id}</div>
            </details>
          </article>
        ))}
        {!rows.length && (
          <p>{needle ? "没有匹配的切块。" : "没有提取到可用切块。"}</p>
        )}
      </div>
    </section>
  );
}

function IndexForm({
  file,
  preview,
  onIndexed,
  onBusy,
}: {
  file: ParsedFile;
  preview: ChunkPreview;
  onIndexed: () => void;
  onBusy: (pending: boolean) => void;
}) {
  const [consent, setConsent] = useState(false);
  const [accepted, setAccepted] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  if (file.readonly) return <p>评测资料仅供预览。</p>;
  if (file.indexed) return <p>该文档已入库，调整预览不会修改原索引。</p>;
  if (file.status === "failed" || !preview.chunks.length)
    return <p>当前解析未通过，无法入库。</p>;
  const partial = file.status === "partial";
  const blocked = !consent || (partial && !accepted) || pending;
  async function save() {
    if (blocked) return;
    setConsent(false);
    setAccepted(false);
    setError("");
    setPending(true);
    onBusy(true);
    try {
      const result = await postDocument<{
        indexed: boolean;
        chunk_count: number;
        duplicate: boolean;
      }>(filePath(file.id) + "/index", {
        preview_id: preview.preview_id,
        confirm_embedding: true,
        accept_partial: partial && accepted,
      });
      if (!result.indexed) throw new Error("服务端未确认写入，请刷新后核对。");
      onIndexed();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setPending(false);
      onBusy(false);
    }
  }
  return (
    <section className="docs-index">
      <h3>正式入库</h3>
      <span>
        {preview.index.backend} · {preview.index.collection}
      </span>
      <p>
        {preview.index.model} · {preview.index.dimensions} 维
      </p>
      {partial && (
        <label className="docs-consent">
          <input
            type="checkbox"
            checked={accepted}
            disabled={pending}
            onChange={(e) => setAccepted(e.target.checked)}
          />
          解析结果仍有问题，我已核对并接受可能的缺漏。
        </label>
      )}
      <label className="docs-consent">
        <input
          type="checkbox"
          checked={consent}
          disabled={pending}
          onChange={(e) => setConsent(e.target.checked)}
        />
        同意将这 {preview.chunks.length}{" "}
        个切块的正文发送给百炼生成向量，并写入上述索引。可能产生费用。
      </label>
      <button className="docs-primary" disabled={blocked} onClick={save}>
        {pending ? "正在生成向量并写入…" : "确认入库"}
      </button>
      {error && (
        <p role="alert" className="docs-alert">
          入库未确认，{error}
        </p>
      )}
    </section>
  );
}

export function DocumentsChunks({
  file,
  onLocate,
  onIndexed,
  onBusy,
}: {
  file: ParsedFile;
  onLocate: (ids: string[]) => void;
  onIndexed: () => void;
  onBusy: (busy: boolean) => void;
}) {
  const [strategy, setStrategy] = useState<Strategy>("structure_aware_v1");
  const [config, setConfig] = useState<Settings>(defaults);
  const [preview, setPreview] = useState<ChunkPreview>();
  const [stored, setStored] = useState(false);
  const [loading, setLoading] = useState(false);
  const [writing, setWriting] = useState(false);
  const [error, setError] = useState("");
  // 固定长度和法律条文只使用最大长度。隐藏的目标长度仍需满足服务端的通用约束。
  const settings =
    strategy === "structure_aware_v1"
      ? config
      : {
          ...config,
          target_tokens: Math.min(
            defaults.target_tokens,
            config.max_tokens || defaults.max_tokens,
          ),
        };
  const issue = invalidSetting(settings);
  const path = filePath(file.id, file.readonly) + "/chunks";
  const busy = loading || writing;

  // 已经入库时先读实际保存的切块，试调参数不会覆盖历史版本。
  useEffect(() => {
    if (file.indexed && !file.readonly) void load(true);
  }, [path, file.indexed, file.readonly]);

  function reset() {
    setPreview(undefined);
    setError("");
    setStored(false);
  }
  async function load(history = false) {
    if (busy || (!history && issue)) return;
    reset();
    setLoading(true);
    try {
      const next = history
        ? await request<ChunkPreview>(path)
        : await postDocument<ChunkPreview>(path + "/preview", {
            strategy,
            ...settings,
          });
      if (history) {
        setStrategy(next.strategy);
        setConfig(next.config);
      }
      setStored(history);
      setPreview(next);
    } catch (err) {
      setError(
        (history ? "读取正式切块失败，" : "生成切块预览失败，") +
          errorText(err),
      );
    } finally {
      setLoading(false);
    }
  }
  return (
    <div className="docs-layout docs-chunks">
      <aside className="docs-controls" aria-label="切块设置">
        <fieldset disabled={busy}>
          <label>
            切块策略
            <select
              value={strategy}
              onChange={(e) => {
                reset();
                setStrategy(e.target.value as Strategy);
                setConfig(defaults);
              }}
            >
              {Object.entries(strategies).map(([key, title]) => (
                <option key={key} value={key}>
                  {title}
                </option>
              ))}
            </select>
          </label>
          <div className="docs-numbers">
            {strategyFields[strategy].map((key) => {
              const [title, , min, max] = fields[key];
              return (
                <label key={key}>
                  {title}
                  <input
                    type="number"
                    min={min}
                    max={max}
                    step="1"
                    value={Number.isNaN(config[key]) ? "" : config[key]}
                    onChange={(e) => {
                      reset();
                      setConfig({ ...config, [key]: e.target.valueAsNumber });
                    }}
                  />
                </label>
              );
            })}
          </div>
          {strategy !== "structure_aware_v1" && (
            <p className="docs-alert">
              {strategy === "fixed_token_v1"
                ? "固定切块按最大 Token 和重叠量分段，不保留精确位置。"
                : "条文模式按字符估算分段。未识别到条文时回退到结构感知。"}
            </p>
          )}
          {issue && (
            <p className="docs-alert" role="alert">
              {issue}
            </p>
          )}
          <div className="docs-actions">
            <button
              className="docs-primary"
              disabled={busy || !!issue}
              onClick={() => void load()}
            >
              生成预览
            </button>
            {file.indexed && !file.readonly && !stored && (
              <button className="docs-plain" onClick={() => void load(true)}>
                查看已入库切块
              </button>
            )}
          </div>
        </fieldset>
        {preview && (
          <>
            <details className="docs-chunk-meta">
              <summary>
                {stored ? "已入库" : "预览"} · {strategies[preview.strategy]}
              </summary>
              <div>规则推荐 · {strategies[preview.recommended]}</div>
              <div>配置标识 · {preview.config_hash}</div>
            </details>
            <IndexForm
              file={file}
              preview={preview}
              onIndexed={onIndexed}
              onBusy={(active) => {
                setWriting(active);
                onBusy(active);
              }}
            />
          </>
        )}
      </aside>
      {preview ? (
        <ChunkList preview={preview} onLocate={onLocate} />
      ) : (
        <div className="docs-chunks-empty">
          {error ? (
            <p className="docs-alert" role="alert">
              {error}
            </p>
          ) : (
            <p role="status">
              {loading
                ? "正在读取切块…"
                : "选择参数后生成预览，查看每块正文、边界和来源。预览不生成向量。"}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
