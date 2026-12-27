import { useState } from "react";
import { request, type Session } from "./api";

interface Props {
  sessions: Session[];
  active: string | null;
  disabled: boolean;
  onOpen: (id: string) => void;
  onRefresh: (rows: Session[]) => void;
}

export function SessionList({
  sessions,
  active,
  disabled,
  onOpen,
  onRefresh,
}: Props) {
  const [archived, setArchived] = useState<Session[] | null>(null);
  const [menu, setMenu] = useState("");
  const [editing, setEditing] = useState("");
  const [name, setName] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const locked = disabled || pending;
  const trash = "/api/sessions?archived=true";
  async function run(action: () => Promise<void>) {
    setPending(true);
    setError("");
    try {
      await action();
      setMenu("");
      setEditing("");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "会话操作失败");
    } finally {
      setPending(false);
    }
  }
  function change(
    id: string,
    patch: Partial<Session> & { archived?: boolean },
  ) {
    void run(async () => {
      await request("/api/sessions/" + encodeURIComponent(id), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      onRefresh(await request<Session[]>("/api/sessions"));
      if (archived) setArchived(await request<Session[]>(trash));
    });
  }
  return (
    <>
      <div className="section-heading">
        <span>{archived ? "回收站" : "最近对话"}</span>
        <button
          className="archive-switch"
          disabled={locked}
          onClick={() =>
            void run(async () =>
              setArchived(archived ? null : await request<Session[]>(trash)),
            )
          }
        >
          {archived ? "返回" : "回收站"}
        </button>
      </div>
      {error && (
        <div role="alert" className="message-error">
          {error}
        </div>
      )}
      <div
        className="session-list"
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            setMenu("");
            setEditing("");
          }
        }}
        onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) setMenu("");
        }}
      >
        {(archived ?? sessions).map((s) => (
          <div className="session-row" key={s.id}>
            {editing === s.id ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (name.trim()) change(s.id, { title: name.trim() });
                }}
              >
                <input
                  autoFocus
                  aria-label="对话名称"
                  maxLength={80}
                  disabled={locked}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
                <button type="submit" disabled={locked || !name.trim()}>
                  保存
                </button>
                <button
                  type="button"
                  disabled={locked}
                  onClick={() => setEditing("")}
                >
                  取消
                </button>
              </form>
            ) : (
              <>
                <button
                  title={s.title}
                  className={active === s.id ? "selected" : ""}
                  disabled={locked || !!archived}
                  onClick={() => {
                    setMenu("");
                    onOpen(s.id);
                  }}
                >
                  {s.pinned && (
                    <svg
                      aria-label="已置顶"
                      viewBox="0 0 16 16"
                      width="14"
                      height="14"
                      fill="currentColor"
                    >
                      <path d="M5 2h6l-1 1v4l2 2v1H9l-1 5-1-5H4V9l2-2V3z" />
                    </svg>
                  )}
                  <span>{s.title}</span>
                </button>
                {archived ? (
                  <button
                    className="session-more restore"
                    disabled={locked}
                    onClick={() => change(s.id, { archived: false })}
                  >
                    恢复
                  </button>
                ) : (
                  <button
                    className="session-more"
                    aria-label="对话操作"
                    aria-expanded={menu === s.id}
                    disabled={locked}
                    onClick={() => setMenu(menu === s.id ? "" : s.id)}
                  >
                    ···
                  </button>
                )}
                {menu === s.id && (
                  <div className="session-tools">
                    <button
                      disabled={locked}
                      onClick={() => change(s.id, { pinned: !s.pinned })}
                    >
                      {s.pinned ? "取消置顶" : "置顶"}
                    </button>
                    <button
                      disabled={locked}
                      onClick={() => {
                        setEditing(s.id);
                        setName(s.title);
                        setMenu("");
                      }}
                    >
                      重命名
                    </button>
                    <button
                      disabled={locked}
                      onClick={() => change(s.id, { archived: true })}
                    >
                      移入回收站
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        ))}
        {!(archived ?? sessions).length && (
          <p className="muted sidebar-empty">
            {archived ? "回收站为空" : "还没有对话，从一个问题开始。"}
          </p>
        )}
      </div>
    </>
  );
}
