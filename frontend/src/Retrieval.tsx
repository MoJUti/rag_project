import { useRef, useState } from "react";
import type { Prepared } from "./api";
import type {
  Candidate,
  ChoiceKey,
  RetrievalCatalog,
  RetrievalConfig,
} from "./RetrievalTypes";
import "./Retrieval.css";

const optionLabels: Record<ChoiceKey, string> = {
  retrieval_strategy: "召回方式",
  bm25_tokenizer: "中文分词",
  rerank_strategy: "候选重排",
  query_resolution_strategy: "历史消歧",
  evidence_expansion: "证据扩展",
};
const keys = Object.keys(optionLabels) as ChoiceKey[];
const presets = [
  { title: "混合召回", strategy: "hybrid_rrf", caption: "向量 + BM25" },
  { title: "关键词优先", strategy: "bm25", caption: "仅 BM25" },
  { title: "向量优先", strategy: "dense", caption: "仅向量" },
];

function limitFor(catalog: RetrievalCatalog, strategy: string) {
  return strategy === "hybrid_rrf"
    ? Math.min(catalog.max_k, catalog.hybrid_max_k)
    : catalog.max_k;
}

// 预设是完整的检索组合，不继承草稿中已开启的外部重排或历史消歧。
function presetConfig(
  defaults: RetrievalConfig,
  strategy: string,
): RetrievalConfig {
  return {
    ...defaults,
    retrieval_strategy: strategy,
    bm25_tokenizer: strategy === "dense" ? defaults.bm25_tokenizer : "mixed",
    rerank_strategy: "none",
    query_resolution_strategy: "original",
    evidence_expansion: "none",
    hybrid_final_k: 10,
  };
}

function matches(first: RetrievalConfig, second: RetrievalConfig) {
  return (Object.keys(first) as (keyof RetrievalConfig)[]).every(
    (key) => first[key] === second[key],
  );
}

function problem(
  catalog: RetrievalCatalog,
  draft: RetrievalConfig,
  limit: number,
) {
  for (const key of keys) {
    const option = catalog.options[key].find(
      (choice) => choice.id === draft[key],
    );
    if (!option?.available)
      return `${optionLabels[key]}不可用，${option?.reason || "请选择其他选项"}。`;
  }
  const final = draft.hybrid_final_k;
  if (!Number.isInteger(final) || final < 1 || final > limit)
    return `最终块数需填写 1 到 ${limit} 之间的整数。`;
  if (draft.rerank_strategy !== "none") {
    const count = draft.rerank_candidate_k;
    if (!Number.isInteger(count) || count < final || count > limit)
      return `重排候选数需填写 ${final} 到 ${limit} 之间的整数。`;
  }
  return "";
}

export function RetrievalPicker({
  catalog,
  value,
  onChange,
  disabled,
}: {
  catalog: RetrievalCatalog;
  value?: RetrievalConfig;
  onChange: (value: RetrievalConfig | undefined) => void;
  disabled: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(value ?? catalog.defaults);
  const limit = limitFor(catalog, draft.retrieval_strategy);
  const choices = presets.map((preset) => {
    const settings = presetConfig(catalog.defaults, preset.strategy);
    const reason = problem(
      catalog,
      settings,
      limitFor(catalog, preset.strategy),
    );
    return { ...preset, settings, reason };
  });
  const rerank = draft.rerank_strategy !== "none";
  const invalid = problem(catalog, draft, limit);
  const numbers = [
    ["hybrid_final_k", "最终块数"],
    ["rerank_candidate_k", "重排候选数"],
  ] as const;
  function apply() {
    if (disabled || invalid) return;
    onChange(matches(draft, catalog.defaults) ? undefined : draft);
    dialog.current?.close();
  }
  return (
    <>
      <button
        className={`toggle retrieval-trigger ${value ? "active" : ""}`}
        disabled={disabled}
        aria-haspopup="dialog"
        onClick={() => {
          setDraft(value ?? catalog.defaults);
          dialog.current?.showModal();
        }}
      >
        <svg
          aria-hidden="true"
          viewBox="0 0 18 18"
          width="15"
          height="15"
          stroke="currentColor"
          strokeWidth="1.5"
          fill="none"
          strokeLinecap="round"
        >
          <path d="M2 5h2m4 0h8M2 13h8m4 0h2" />
          <circle cx="6" cy="5" r="2" />
          <circle cx="12" cy="13" r="2" />
        </svg>
        检索策略
      </button>
      <dialog
        className="retrieval-dialog"
        ref={dialog}
        aria-label="检索策略"
        onClick={(e) => {
          if (e.target === e.currentTarget) dialog.current?.close();
        }}
      >
        <div>
          <header>
            <h2>检索策略</h2>
            <button
              className="retrieval-link"
              onClick={() => setDraft(catalog.defaults)}
              disabled={disabled}
            >
              恢复默认
            </button>
          </header>
          <div role="group" aria-label="检索预设" className="retrieval-presets">
            {choices.map(({ title, settings, caption, reason }) => (
              <button
                type="button"
                key={title}
                aria-label={title}
                aria-pressed={matches(draft, settings)}
                disabled={disabled || !!reason}
                title={reason || caption}
                onClick={() => setDraft(settings)}
              >
                {title}
                <small>{caption}</small>
              </button>
            ))}
          </div>
          {[...new Set(choices.map(({ reason }) => reason))]
            .filter((reason) => reason && reason !== invalid)
            .map((reason) => (
              <p key={reason} className="retrieval-disabled">
                {reason}
              </p>
            ))}
          <details
            className="retrieval-advanced"
            open={window.innerHeight >= 700}
          >
            <summary>
              高级设置
              <span>
                {
                  presets.find(
                    (item) => item.strategy === draft.retrieval_strategy,
                  )?.caption
                }
                {draft.retrieval_strategy !== "dense" &&
                  (draft.bm25_tokenizer === "mixed"
                    ? " · 字词混合"
                    : " · 单字")}
                {" · "}
                {draft.hybrid_final_k || "—"} 块
              </span>
            </summary>
            <div className="retrieval-fields">
              {keys.map((key) => {
                const inactive =
                  key === "bm25_tokenizer" &&
                  draft.retrieval_strategy === "dense";
                return (
                  <label key={key}>
                    {optionLabels[key]}
                    <select
                      value={draft[key]}
                      disabled={disabled || inactive}
                      onChange={(event) => {
                        const selected = event.target.value;
                        // 关闭重排后隐藏的候选数不应保留非法值。
                        const next = { ...draft, [key]: selected };
                        if (key === "rerank_strategy" && selected === "none")
                          next.rerank_candidate_k =
                            catalog.defaults.rerank_candidate_k;
                        setDraft(next);
                      }}
                    >
                      {catalog.options[key].map((item) => (
                        <option
                          key={item.id}
                          value={item.id}
                          disabled={!item.available}
                        >
                          {item.label}
                          {!item.available && `（${item.reason}）`}
                        </option>
                      ))}
                    </select>
                  </label>
                );
              })}
              <div>
                {numbers.map(([key, title]) => {
                  if (key === "rerank_candidate_k" && !rerank) return null;
                  return (
                    <label key={key}>
                      {title}
                      <input
                        type="number"
                        min={1}
                        max={limit}
                        step="1"
                        disabled={disabled}
                        value={Number.isNaN(draft[key]) ? "" : draft[key]}
                        onChange={(e) =>
                          setDraft({ ...draft, [key]: e.target.valueAsNumber })
                        }
                      />
                    </label>
                  );
                })}
              </div>
              <p>
                当前最多 {limit} 块，
                {draft.evidence_expansion === "neighbors"
                  ? "可另加相邻证据。"
                  : "去重后可能更少。"}
              </p>
            </div>
          </details>
          {invalid && <p role="alert">{invalid}</p>}
          <div className="retrieval-impact">
            {draft.retrieval_strategy !== "bm25" && (
              <p>向量召回将问题发给百炼生成向量。</p>
            )}
            {rerank && <p>重排将问题和候选正文发给百炼，可能增加费用。</p>}
            {draft.query_resolution_strategy === "glm_history" && (
              <p>历史消歧将问题和会话上下文发给智谱。</p>
            )}
            {draft.retrieval_strategy === "bm25" && !rerank && (
              <p>BM25 仅在本地召回。</p>
            )}
            <p>应用后仅影响当前对话，回答模型不变。</p>
          </div>
          <footer>
            <button
              className="retrieval-link"
              onClick={() => dialog.current?.close()}
            >
              取消
            </button>
            <button
              className="retrieval-apply"
              disabled={!!invalid || disabled}
              onClick={apply}
            >
              应用到后续提问
            </button>
          </footer>
        </div>
      </dialog>
    </>
  );
}

const stageNames: Record<string, string> = {
  dense: "向量",
  bm25: "BM25",
  fusion: "融合",
  route_fusion: "融合",
  rerank: "重排",
};

function CandidateRow({
  item,
  evidence,
}: {
  item: Candidate;
  evidence?: string;
}) {
  const name = item.source.split(/[\\/]/).pop() || item.source;
  return (
    <li>
      <div className="candidate-rank">
        <strong>#{item.rank}</strong>
        <span title={item.score?.toString()}>
          {item.score == null ? "无分数" : Number(item.score.toPrecision(5))}
        </span>
        {evidence && <b>{evidence}</b>}
      </div>
      <div className="candidate-title">{name}</div>
      {(item.dense_rank != null || item.bm25_rank != null) && (
        <div className="candidate-change">
          向量 {item.dense_rank ?? "—"} · BM25 {item.bm25_rank ?? "—"} → 融合{" "}
          {item.rank}
        </div>
      )}
      {item.previous_rank != null && (
        <div className="candidate-change">
          重排前 {item.previous_rank} → 重排后 {item.rank}
        </div>
      )}
      <p>{item.preview}</p>
      <details>
        <summary>切块 ID</summary>
        {item.chunk_id}
      </details>
    </li>
  );
}

export function CandidateList({ stages }: { stages: Prepared["stages"] }) {
  const [selected, setSelected] = useState(0);
  const ranked = stages.filter((stage) =>
    Array.isArray(stage.metadata?.candidates),
  );
  const current = ranked[selected] ?? ranked[0];
  const result = stages.find((stage) => stage.stage === "evidence");
  // 与后端回答证据的编号规则保持一致，同一块重复出现时按首次位置编号。
  const evidence = new Map(
    Array.from(new Set(result?.chunk_ids), (id, index) => [
      id,
      `S${index + 1}`,
    ]),
  );
  if (!current)
    return (
      <div className="panel-content muted">本次没有可查看的候选排名。</div>
    );
  const rows = current.metadata?.candidates ?? [];
  const expanded = result?.added_chunk_ids ?? [];
  return (
    <section className="panel-content candidates" aria-label="候选排名">
      <div className="candidate-routes">
        {ranked.map((stage, i) => (
          <button
            key={i}
            aria-pressed={stage === current}
            onClick={() => setSelected(i)}
          >
            {stageNames[stage.stage] ?? stage.stage}{" "}
            {stage.metadata?.candidates?.length}
          </button>
        ))}
      </div>
      {current.queries?.length > 0 && (
        <div className="candidate-query">{current.queries.join("、")}</div>
      )}
      <div className="candidate-title">
        {current.metadata?.score_label || "名次"}
      </div>
      {expanded.length > 0 && (
        <p>
          额外加入的相邻证据 ·{" "}
          {expanded.map((id) => evidence.get(id) ?? id).join("、")}
        </p>
      )}
      <ol key={selected}>
        {rows.map((item) => (
          <CandidateRow
            key={item.rank}
            item={item}
            evidence={evidence.get(item.chunk_id)}
          />
        ))}
      </ol>
      {!rows.length && <p>该阶段没有命中切块。</p>}
    </section>
  );
}
