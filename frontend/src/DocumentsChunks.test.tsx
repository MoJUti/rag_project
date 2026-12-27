// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { DocumentsChunks } from "./DocumentsChunks";
import { Documents } from "./Documents";
import type { ParsedFile } from "./DocumentsApi";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const file: ParsedFile = {
  id: "doc_1",
  filename: "测试.txt",
  format: "txt",
  size_bytes: 10,
  route: "local_text",
  state: "ready",
  stage: "完成",
  error: null,
  status: "success",
  indexed: false,
  score: 1,
  metrics: [],
  issues: [],
  targets: [],
  source_available: true,
  can_review: false,
  elements: [],
};
const preview = {
  config: {
    target_tokens: 600,
    max_tokens: 800,
    overlap_tokens: 80,
    table_rows_per_chunk: 20,
  },
  strategy: "structure_aware_v1",
  recommended: "structure_aware_v1",
  config_hash: "sample",
  preview_id: "token-1",
  total_tokens: 13,
  warnings: [],
  index: {
    backend: "chroma",
    collection: "test",
    model: "text-embedding-v4",
    dimensions: 2048,
  },
  chunks: [
    {
      id: "chunk_1",
      text: "结构化内容",
      type: "text",
      token_count: 13,
      section_path: ["章节一"],
      locations: ["页 1"],
      element_ids: ["el_1"],
    },
  ],
};

function setup(doc: ParsedFile = file) {
  const fetchMock = vi.fn();
  const props = {
    file: doc,
    onLocate: vi.fn(),
    onIndexed: vi.fn(),
    onBusy: vi.fn(),
  };
  vi.stubGlobal("fetch", fetchMock);
  render(<DocumentsChunks {...props} />);
  return { ...props, fetchMock };
}

it("使用结构感知默认参数预览，定位到原文，改变参数后清除过期预览和授权", async () => {
  const { fetchMock, onLocate } = setup();
  expect(fetchMock).not.toHaveBeenCalled();
  fetchMock.mockResolvedValueOnce(Response.json(preview));
  fireEvent.click(screen.getByText("生成预览"));
  expect(await screen.findByText("结构化内容")).toBeTruthy();
  expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
    strategy: "structure_aware_v1",
    ...preview.config,
  });
  fireEvent.click(screen.getByText("定位原文"));
  expect(onLocate).toHaveBeenCalledWith(["el_1"]);
  const commit = screen.getByText("确认入库") as HTMLButtonElement;
  expect(commit.disabled).toBe(true);
  fireEvent.click(screen.getByRole("checkbox"));
  expect(commit.disabled).toBe(false);
  fireEvent.change(screen.getByLabelText("目标 Token"), {
    target: { value: "801" },
  });
  expect(screen.queryByText("确认入库")).toBeNull();
  expect(screen.queryByText("结构化内容")).toBeNull();
  expect(screen.getByRole("alert").textContent).toContain("不能超过");
  expect((screen.getByText("生成预览") as HTMLButtonElement).disabled).toBe(
    true,
  );
  fireEvent.change(screen.getByLabelText("目标 Token"), {
    target: { value: "500" },
  });
  fireEvent.change(screen.getByLabelText("重叠 Token"), {
    target: { value: "800" },
  });
  expect(screen.getByRole("alert").textContent).toContain("必须小于");
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("部分通过的文档需确认质量与费用，入库只引用本次预览", async () => {
  const { fetchMock, onIndexed, onBusy } = setup({
    ...file,
    status: "partial",
  });
  fetchMock
    .mockResolvedValueOnce(Response.json(preview))
    .mockResolvedValueOnce(
      Response.json({ indexed: true, chunk_count: 1, duplicate: false }),
    );
  fireEvent.click(screen.getByText("生成预览"));
  const commit = (await screen.findByText("确认入库")) as HTMLButtonElement;
  fireEvent.click(screen.getByLabelText(/发送给百炼/));
  expect(commit.disabled).toBe(true);
  fireEvent.click(screen.getByLabelText(/可能的缺漏/));
  fireEvent.click(commit);
  fireEvent.click(commit);
  await waitFor(() => expect(onIndexed).toHaveBeenCalledTimes(1));
  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(fetchMock.mock.calls[1][0]).toBe("/api/documents/doc_1/index");
  expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
    preview_id: "token-1",
    confirm_embedding: true,
    accept_partial: true,
  });
  expect(onBusy.mock.calls).toEqual([[true], [false]]);
});

it("切换固定长度与法律条文可独立试算，只读资料不展示入库入口", async () => {
  const { fetchMock } = setup({ ...file, readonly: true });
  for (const strategy of ["fixed_token_v1", "legal_article_v1"]) {
    fireEvent.change(screen.getByRole("combobox"), {
      target: { value: strategy },
    });
    expect(screen.queryByLabelText("目标 Token")).toBeNull();
    expect(screen.queryByLabelText("每块表格行数")).toBeNull();
    expect(!!screen.queryByLabelText("重叠 Token")).toBe(
      strategy === "fixed_token_v1",
    );
    fireEvent.change(screen.getByLabelText("最大 Token"), {
      target: { value: "256" },
    });
    fetchMock.mockResolvedValueOnce(Response.json({ ...preview, strategy }));
    fireEvent.click(screen.getByText("生成预览"));
    expect(await screen.findByText("评测资料仅供预览。")).toBeTruthy();
    expect(fetchMock.mock.calls.at(-1)?.[0]).toBe(
      "/api/documents/evaluations/doc_1/chunks/preview",
    );
    expect(JSON.parse(fetchMock.mock.calls.at(-1)?.[1].body)).toMatchObject({
      strategy,
      max_tokens: 256,
      target_tokens: 256,
    });
    expect(screen.queryByText("确认入库")).toBeNull();
  }
});

it("历史切块使用保存的配置，不重复向量化", async () => {
  const fetchMock = vi.fn().mockResolvedValueOnce(
    Response.json({
      ...preview,
      config: { ...preview.config, max_tokens: 960 },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  render(
    <DocumentsChunks
      file={{ ...file, indexed: true }}
      onLocate={vi.fn()}
      onIndexed={vi.fn()}
      onBusy={vi.fn()}
    />,
  );
  await screen.findByText("结构化内容");
  expect((screen.getByLabelText("最大 Token") as HTMLInputElement).value).toBe(
    "960",
  );
  expect(screen.queryByText("确认入库")).toBeNull();
  expect(fetchMock.mock.calls[0][0]).toBe("/api/documents/doc_1/chunks");
});

it("入库未确认时不宣称成功，不自动重试并清除授权", async () => {
  const { fetchMock, onIndexed } = setup();
  fetchMock
    .mockResolvedValueOnce(Response.json(preview))
    .mockResolvedValueOnce(
      Response.json({ detail: "预览失效" }, { status: 409 }),
    );
  fireEvent.click(screen.getByText("生成预览"));
  fireEvent.click(await screen.findByRole("checkbox"));
  fireEvent.click(screen.getByText("确认入库"));
  expect((await screen.findByRole("alert")).textContent).toContain("预览失效");
  expect(onIndexed).not.toHaveBeenCalled();
  expect((screen.getByText("确认入库") as HTMLButtonElement).disabled).toBe(
    true,
  );
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("从切块定位到解析页再回来仍保留预览，成功写入后刷新文档状态", async () => {
  const detail = {
    ...file,
    elements: [
      { id: "el_1", type: "paragraph", text: "原文段落", location: "行 1" },
    ],
  };
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json(detail))
    .mockResolvedValueOnce(Response.json(preview))
    .mockResolvedValueOnce(
      Response.json({ indexed: true, chunk_count: 1, duplicate: false }),
    )
    .mockResolvedValueOnce(Response.json({ ...detail, indexed: true }));
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} initialDocument={{ id: file.id }} />);
  fireEvent.click(await screen.findByText("切块预览"));
  fireEvent.click(screen.getByText("生成预览"));
  fireEvent.click(await screen.findByText("定位原文"));
  expect(
    screen.getByText("原文段落").closest("article")?.dataset.selected,
  ).toBe("true");
  fireEvent.click(screen.getByText("切块预览"));
  fireEvent.click(screen.getByLabelText(/发送给百炼/));
  fireEvent.click(screen.getByText("确认入库"));
  await screen.findByText(/入库完成/);
  expect(fetchMock).toHaveBeenCalledTimes(4);
  expect(screen.queryByText("确认入库")).toBeNull();
});
