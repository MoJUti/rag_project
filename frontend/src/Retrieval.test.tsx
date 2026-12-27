// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { Prepared } from "./api";
import type { Candidate, RetrievalConfig } from "./RetrievalTypes";
import { CandidateList, RetrievalPicker } from "./Retrieval";
import { catalog, prepareDialog } from "./Retrieval.fixture";

afterEach(cleanup);

function openPicker(value?: RetrievalConfig, provided = catalog) {
  const onChange = vi.fn();
  render(
    <RetrievalPicker
      catalog={provided}
      value={value}
      onChange={onChange}
      disabled={false}
    />,
  );
  const dialog = prepareDialog();
  const trigger = screen.getByRole("button", { name: "检索策略" });
  fireEvent.click(trigger);
  return {
    trigger,
    onChange,
    dialog,
    apply: screen.getByRole("button", {
      name: "应用到后续提问",
    }) as HTMLButtonElement,
  };
}
function change(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

it.each([
  ["混合召回", "hybrid_rrf", "mixed"],
  ["关键词优先", "bm25", "mixed"],
  ["向量优先", "dense", "char"],
])(
  "「%s」在应用后才切换整套检索参数，不沿用外部重排或历史消歧",
  (name, strategy, tokenizer) => {
    const { onChange, apply } = openPicker({
      ...catalog.defaults,
      rerank_strategy: "qwen3.7-text-rerank",
      query_resolution_strategy: "glm_history",
      hybrid_final_k: 5,
    });
    const preset = screen.getByRole("button", { name });
    fireEvent.click(preset);
    expect(preset.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText(/回答模型不变/)).toBeTruthy();
    expect(screen.queryByText(/候选正文发给百炼|发给智谱/)).toBeNull();
    expect(!!screen.queryByText(/向量召回将问题/)).toBe(strategy !== "bm25");
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.click(apply);
    expect(onChange).toHaveBeenCalledWith({
      ...catalog.defaults,
      retrieval_strategy: strategy,
      bm25_tokenizer: tokenizer,
    });
  },
);

it("外部向量不可用时仅允许关键词预设，可进一步调整后应用", () => {
  const provided = {
    ...catalog,
    options: {
      ...catalog.options,
      retrieval_strategy: catalog.options.retrieval_strategy.map((item) =>
        item.id === "bm25"
          ? item
          : { ...item, available: false, reason: "未配置百炼密钥" },
      ),
    },
  };
  const { onChange, apply } = openPicker(undefined, provided);
  for (const name of ["混合召回", "向量优先"]) {
    expect(
      (screen.getByRole("button", { name }) as HTMLButtonElement).disabled,
    ).toBe(true);
  }
  expect(apply.disabled).toBe(true);
  const local = screen.getByRole("button", { name: "关键词优先" });
  fireEvent.click(local);
  expect(apply.disabled).toBe(false);
  expect(screen.getByText(/未配置百炼密钥/, { selector: "p" })).toBeTruthy();
  change("最终块数", "12");
  expect(local.getAttribute("aria-pressed")).toBe("false");
  fireEvent.click(apply);
  expect(onChange).toHaveBeenCalledWith({
    ...catalog.defaults,
    retrieval_strategy: "bm25",
    bm25_tokenizer: "mixed",
    hybrid_final_k: 12,
  });
});

it("根据选项提示外发范围并禁用未配置的选项，应用前不修改检索设置", () => {
  const { onChange, dialog, apply } = openPicker();
  expect(
    (screen.getByRole("option", { name: /缺少切块目录/ }) as HTMLOptionElement)
      .disabled,
  ).toBe(true);
  expect(screen.getByText(/向量召回将问题/)).toBeTruthy();
  change("召回方式", "dense");
  expect(
    (screen.getByLabelText("中文分词") as HTMLSelectElement).disabled,
  ).toBe(true);
  change("召回方式", "bm25");
  expect(screen.queryByText(/向量召回将问题/)).toBeNull();
  expect(screen.getByText(/本地召回/)).toBeTruthy();
  change("中文分词", "mixed");
  change("历史消歧", "glm_history");
  change("候选重排", "qwen3.7-text-rerank");
  expect(screen.getByText(/发给智谱/)).toBeTruthy();
  expect(screen.getByText(/候选正文发给百炼/)).toBeTruthy();
  expect(onChange).not.toHaveBeenCalled();
  fireEvent.click(apply);
  expect(onChange).toHaveBeenCalledWith({
    ...catalog.defaults,
    retrieval_strategy: "bm25",
    bm25_tokenizer: "mixed",
    query_resolution_strategy: "glm_history",
    rerank_strategy: "qwen3.7-text-rerank",
  });
  expect(dialog.open).toBe(false);
});

it("取消不保留上次草稿，恢复默认后清除请求覆盖项", () => {
  const { onChange, trigger, apply } = openPicker({
    ...catalog.defaults,
    hybrid_final_k: 5,
  });
  change("最终块数", "7");
  fireEvent.click(screen.getByText("取消"));
  expect(onChange).not.toHaveBeenCalled();
  fireEvent.click(trigger);
  expect((screen.getByLabelText("最终块数") as HTMLInputElement).value).toBe(
    "5",
  );
  fireEvent.click(screen.getByText("恢复默认"));
  fireEvent.click(apply);
  expect(onChange).toHaveBeenCalledWith(undefined);
});

it("混合召回按两路合计限制上限，单路按配置限制，关闭重排清除非法候选数", () => {
  const { onChange, apply } = openPicker();
  for (const value of ["", "0", "4.5", "41"]) {
    change("最终块数", value);
    expect(screen.getByRole("alert").textContent).toContain("1 到 40");
    expect(apply.disabled).toBe(true);
  }
  change("召回方式", "dense");
  expect(apply.disabled).toBe(false);
  change("候选重排", "qwen3.7-text-rerank");
  expect(screen.getByRole("alert").textContent).toContain("41 到 100");
  change("重排候选数", "41");
  expect(apply.disabled).toBe(false);
  change("重排候选数", "101");
  expect(apply.disabled).toBe(true);
  change("候选重排", "none");
  expect(screen.queryByLabelText("重排候选数")).toBeNull();
  fireEvent.click(apply);
  expect(onChange).toHaveBeenCalledWith({
    ...catalog.defaults,
    retrieval_strategy: "dense",
    hybrid_final_k: 41,
  });
});

const candidate: Candidate = {
  source: "data/报告.pdf",
  preview: "<a>证据摘录</a>",
  rank: 1,
  score: 0.03125,
  chunk_id: "seed",
};
function stage(
  name: string,
  candidates?: Candidate[],
): Prepared["stages"][number] {
  return {
    stage: name,
    queries: [],
    elapsed_ms: 1,
    chunk_ids: [],
    metadata: candidates
      ? { score_label: name + " 分数", candidates }
      : undefined,
  };
}
it("展示召回、融合和重排名次变化，并根据最终证据顺序关联新增切块", () => {
  render(
    <CandidateList
      stages={[
        { ...stage("dense", [candidate]), queries: ["当年收入"] },
        stage("recall"),
        stage("fusion", [{ ...candidate, dense_rank: 1, bm25_rank: null }]),
        stage("rerank", [{ ...candidate, previous_rank: 3, score: null }]),
        {
          ...stage("evidence"),
          chunk_ids: ["neighbor", "neighbor", "seed"],
          added_chunk_ids: ["neighbor"],
        },
      ]}
    />,
  );
  expect(screen.getByText("当年收入")).toBeTruthy();
  expect(screen.getByText("报告.pdf")).toBeTruthy();
  expect(screen.getByText("0.03125")).toBeTruthy();
  expect(screen.getByText(candidate.preview)).toBeTruthy();
  expect(screen.getByText(/额外加入的相邻证据 · S1/)).toBeTruthy();
  expect(screen.getByText("S2")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "融合 1" }));
  expect(screen.getByText("向量 1 · BM25 — → 融合 1")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "重排 1" }));
  expect(screen.getByText("重排前 3 → 重排后 1")).toBeTruthy();
  expect(screen.getByText("无分数")).toBeTruthy();
});
it("区分旧会话没有候选记录与新请求未命中", () => {
  const { rerender } = render(<CandidateList stages={[stage("recall")]} />);
  expect(screen.getByText(/没有可查看的候选排名/)).toBeTruthy();
  rerender(<CandidateList stages={[stage("bm25", [])]} />);
  expect(screen.getByText(/没有命中切块/)).toBeTruthy();
});
