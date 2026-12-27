import { request } from "./api";
import { useEffect, useState } from "react";

export interface DocumentLink {
  id: string;
  readonly?: boolean;
  location?: string;
  source?: Record<string, unknown>;
}

export interface DocumentSummary {
  id: string;
  readonly?: boolean;
  filename: string;
  format: string;
  size_bytes: number;
  route: "local_text" | "mineru_html" | "mineru_document";
  state: "running" | "ready" | "error";
  stage: string;
  error: string | null;
  status: "success" | "partial" | "failed" | null;
  indexed: boolean;
}

export interface TextElement {
  id: string;
  type: string;
  text: string;
  location: string;
  source_location?: Record<string, unknown> | null;
}

export interface ReviewTarget {
  locator: string;
  location: string;
  page_number: number | null;
  anomalies: string[];
  requires_vision: boolean;
  status: string;
  element_ids: string[];
}

export interface ParsedFile extends DocumentSummary {
  source_available: boolean;
  score: number | null;
  metrics: { name: string; score: number; passed: boolean }[];
  issues: { code: string; message: string; severity: string }[];
  targets: ReviewTarget[];
  elements: TextElement[];
  can_review: boolean;
}

export const docsPath = "/api/documents";
export const evaluationPath = `${docsPath}/evaluations`;
export const filePath = (id: string, readonly = false) =>
  `${readonly ? evaluationPath : docsPath}/${encodeURIComponent(id)}`;
export const errorText = (err: unknown) =>
  err instanceof Error ? err.message : String(err);

export function postDocument<T>(url: string, body: object): Promise<T> {
  return request<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

// 只轮询有任务运行的页面。离开文档时终止读取，不重复提交解析或复核请求。
export function useDocuments<T extends DocumentSummary[] | ParsedFile>(
  url: string,
) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    let timer: number;
    async function load() {
      try {
        const next = await request<T>(url, { signal });
        if (signal.aborted) return;
        setData(next);
        const rows = Array.isArray(next) ? next : [next];
        if (rows.some((item) => item.state === "running"))
          timer = window.setTimeout(load, 1200);
      } catch (err) {
        if (!signal.aborted) setError(errorText(err));
      }
    }
    void load();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [url, revision]);
  function refresh() {
    setError("");
    setData(undefined);
    setRevision((value) => value + 1);
  }
  return { data, error, refresh };
}
