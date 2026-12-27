export type ChoiceKey =
  | "retrieval_strategy"
  | "bm25_tokenizer"
  | "rerank_strategy"
  | "query_resolution_strategy"
  | "evidence_expansion";

export type RetrievalConfig = Record<ChoiceKey, string> & {
  hybrid_final_k: number;
  rerank_candidate_k: number;
};

export interface RetrievalCatalog {
  defaults: RetrievalConfig;
  max_k: number;
  hybrid_max_k: number;
  options: Record<
    ChoiceKey,
    {
      id: string;
      label: string;
      available: boolean;
      reason: string;
    }[]
  >;
}

export interface Candidate {
  chunk_id: string;
  source: string;
  preview: string;
  rank: number;
  score: number | null;
  dense_rank?: number | null;
  bm25_rank?: number | null;
  previous_rank?: number | null;
}

export interface CandidateMetadata {
  score_label?: string;
  candidates?: Candidate[];
}
