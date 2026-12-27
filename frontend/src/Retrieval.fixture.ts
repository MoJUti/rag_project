import type { RetrievalCatalog } from "./RetrievalTypes";

function option(id: string, reason = "") {
  return { id, label: id, available: !reason, reason };
}
export const catalog: RetrievalCatalog = {
  defaults: {
    retrieval_strategy: "hybrid_rrf",
    bm25_tokenizer: "char",
    rerank_strategy: "none",
    query_resolution_strategy: "original",
    evidence_expansion: "none",
    hybrid_final_k: 10,
    rerank_candidate_k: 40,
  },
  max_k: 100,
  hybrid_max_k: 40,
  options: {
    retrieval_strategy: [option("dense"), option("hybrid_rrf"), option("bm25")],
    bm25_tokenizer: [option("char"), option("mixed")],
    rerank_strategy: [option("none"), option("qwen3.7-text-rerank")],
    query_resolution_strategy: [option("original"), option("glm_history")],
    evidence_expansion: [option("none"), option("neighbors", "缺少切块目录")],
  },
};

export function prepareDialog() {
  // jsdom 未实现原生弹窗方法，只模拟可见状态。
  const dialog = document.querySelector(
    ".retrieval-dialog",
  ) as HTMLDialogElement;
  dialog.showModal = () => {
    dialog.open = true;
  };
  dialog.close = () => {
    dialog.open = false;
  };
  return dialog;
}
