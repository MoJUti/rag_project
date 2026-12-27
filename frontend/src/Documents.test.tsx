// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { Documents } from "./Documents";
import type { ParsedFile } from "./DocumentsApi";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const file: ParsedFile = {
  id: "doc_1",
  filename: "资料.md",
  format: "markdown",
  size_bytes: 1024,
  route: "local_text",
  state: "ready",
  stage: "解析完成",
  error: null,
  status: "success",
  indexed: false,
  score: 1,
  metrics: [{ name: "nonempty_content", score: 1, passed: true }],
  issues: [],
  targets: [],
  source_available: true,
  can_review: false,
  elements: Array.from({ length: 45 }, (_, i) => ({
    id: String(i),
    type: "paragraph",
    location: "页 " + (i + 1),
    source_location: { page_number: i + 1 },
    text: "内容 " + (i + 1) + "。",
  })),
};

it("选择本地文件仅在点击后提交，显示进度并自动轮询到正文", async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(Response.json({ ...file, state: "running" }))
    .mockResolvedValueOnce(
      Response.json({ ...file, state: "running", stage: "正在解析文本" }),
    )
    .mockResolvedValueOnce(Response.json(file));
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} />);
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
  fireEvent.change(screen.getByLabelText("选择文档"), {
    target: { files: [new File(["正文"], file.filename)] },
  });
  expect(fetchMock).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText("开始解析"));
  await screen.findByText("正在解析文本");
  expect(fetchMock.mock.calls[1][1].body.get("confirm_mineru")).toBe("false");
  await screen.findByText("内容 1。", {}, { timeout: 2600 });
  expect(screen.getByText("检查通过")).toBeTruthy();
  expect(fetchMock).toHaveBeenCalledTimes(4);
});

it("外部解析需按本次选择明确同意，选错格式、替换文件、失败后不能直接外发", async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(
      Response.json({ detail: "解析服务未配置" }, { status: 422 }),
    )
    .mockResolvedValueOnce(Response.json([]));
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} />);
  const select = (name: string) =>
    fireEvent.change(screen.getByLabelText("选择文档"), {
      target: { files: [new File(["正文"], name)] },
    });
  select("不支持.exe");
  const button = screen.getByRole("button", {
    name: "开始解析",
  }) as HTMLButtonElement;
  expect(button.disabled).toBe(true);
  expect(screen.getByRole("alert").textContent).toContain("格式不支持");
  select("报告.pdf");
  expect(button.disabled).toBe(true);
  fireEvent.click(screen.getByRole("checkbox"));
  expect(button.disabled).toBe(false);
  select("网页.HTML");
  expect(button.disabled).toBe(true);
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.click(button);
  await screen.findByText("解析服务未配置");
  expect(fetchMock.mock.calls[1][1].body.get("confirm_mineru")).toBe("true");
  expect(button.disabled).toBe(true);
});

it("异常目标跳到实际位置，千问复核单独确认并清理失败状态", async () => {
  const pending = {
    ...file,
    route: "mineru_document",
    format: "pdf",
    filename: "合同.pdf",
    status: "partial",
    can_review: true,
    targets: [
      {
        locator: "page:45",
        location: "页 45",
        page_number: 45,
        anomalies: ["missing_text"],
        requires_vision: true,
        status: "pending",
        element_ids: ["44"],
      },
    ],
  };
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json([pending]))
    .mockResolvedValueOnce(Response.json(pending))
    .mockResolvedValueOnce(
      Response.json({ detail: "千问服务不可用" }, { status: 503 }),
    );
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} />);
  fireEvent.click(await screen.findByText("合同.pdf"));
  fireEvent.click(await screen.findByRole("button", { name: /页 45/ }));
  expect(
    screen.getByText("内容 45。").closest("article")?.dataset.selected,
  ).toBe("true");
  expect(fetchMock).toHaveBeenCalledTimes(2);
  const review = screen.getByText("确认复核") as HTMLButtonElement;
  expect(review.disabled).toBe(true);
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.click(review);
  expect((await screen.findByRole("alert")).textContent).toContain(
    "千问服务不可用",
  );
  expect(review.disabled).toBe(true);
  expect(fetchMock.mock.calls[2][0]).toBe("/api/documents/doc_1/review");
  expect(JSON.parse(fetchMock.mock.calls[2][1].body)).toEqual({
    confirm_qwen: true,
  });
});

it("按证据定位只读内容，HTML 以普通文字展示，不执行嵌入资源", async () => {
  const markup = '<img src="https://example.org/no-load">';
  const fetchMock = vi.fn().mockResolvedValueOnce(
    Response.json({
      ...file,
      readonly: true,
      source_available: false,
      elements: [
        ...file.elements,
        {
          id: "f",
          type: "paragraph",
          location: "页 46",
          source_location: { page_number: 46 },
          text: markup,
        },
      ],
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  render(
    <Documents
      onMenu={vi.fn()}
      initialDocument={{ id: file.id, source: { page_number: 46 } }}
    />,
  );
  expect(
    (await screen.findByText(markup)).closest("article")?.dataset.selected,
  ).toBe("true");
  expect(screen.queryByRole("img")).toBeNull();
  fireEvent.change(screen.getByLabelText("查找正文或位置"), {
    target: { value: "内容 4。" },
  });
  expect(screen.getByText("内容 4。")).toBeTruthy();
  fireEvent.click(screen.getByText("原件"));
  expect(screen.getByText(/未找到原件/)).toBeTruthy();
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("评测资料与同编号上传记录独立，返回后保留来源，不自动调用复核或入库", async () => {
  const sample = { ...file, readonly: true, filename: "评测.md" };
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json([{ ...file, indexed: true }]))
    .mockResolvedValueOnce(Response.json([sample]))
    .mockResolvedValueOnce(Response.json(sample))
    .mockResolvedValueOnce(Response.json([sample]))
    .mockResolvedValueOnce(Response.json([file]));
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} />);
  await screen.findByText("已入库");
  fireEvent.click(screen.getByText("评测资料"));
  const entry = await screen.findByText("评测.md");
  expect(screen.queryByText("已入库")).toBeNull();
  expect(screen.queryByRole("button", { name: "选择文件" })).toBeNull();
  expect(fetchMock.mock.calls[1][0]).toBe("/api/documents/evaluations");
  fireEvent.click(entry);
  const download = await screen.findByText("下载原件");
  const path = "/api/documents/evaluations/doc_1";
  expect(fetchMock.mock.calls[2][0]).toBe(path);
  expect(download.getAttribute("href")).toBe(path + "/source");
  expect(screen.queryByText("确认复核")).toBeNull();
  fireEvent.click(screen.getByText("返回文档列表"));
  await screen.findByText("评测.md");
  expect(fetchMock.mock.calls[3][0]).toBe("/api/documents/evaluations");
  fireEvent.click(screen.getByText("我的上传"));
  await screen.findByText("资料.md");
  expect(fetchMock.mock.calls[4][0]).toBe("/api/documents");
  expect(fetchMock).toHaveBeenCalledTimes(5);
});

it("切换到空评测目录不会留下上传记录或触发后台轮询", async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(Response.json([file]))
    .mockResolvedValueOnce(Response.json([]));
  vi.stubGlobal("fetch", fetchMock);
  render(<Documents onMenu={vi.fn()} />);
  await screen.findByText("资料.md");
  fireEvent.click(screen.getByText("评测资料"));
  await screen.findByText("本机暂无已解析的评测资料。");
  expect(screen.queryByText("资料.md")).toBeNull();
  expect(fetchMock).toHaveBeenCalledTimes(2);
});
