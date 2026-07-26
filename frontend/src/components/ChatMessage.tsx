import { useMemo, type ReactNode } from "react";
import { Bot, User } from "lucide-react";
import ReactMarkdown from "react-markdown";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import type { AnyObj } from "../types";
import { asArray } from "../utils";

// 匹配回答正文中的行内引用：[第 N 页，证据 <evidence_id>]
const INLINE_CITATION_RE =
  /\[第\s*(\d+)\s*页[，,]\s*证据\s*([A-Za-z0-9][A-Za-z0-9_.:-]*)\]/g;

// 把行内引用替换为可点击的 <cite> 标签，并按 evidence_id 去重编号（相同证据共用一个编号）。
function annotateCitations(answer: string): string {
  const numbers = new Map<string, number>();
  return String(answer || "").replace(INLINE_CITATION_RE, (_match, page, eid) => {
    let num = numbers.get(eid);
    if (!num) {
      num = numbers.size + 1;
      numbers.set(eid, num);
    }
    return `<cite class="dl-inline-cite" data-page="${page}" data-eid="${eid}">${num}</cite>`;
  });
}

function CitationBadge({
  page,
  eid,
  label,
  evidence,
  onSelect,
}: {
  page: string;
  eid: string;
  label: ReactNode;
  evidence: AnyObj[];
  onSelect: (evidence: AnyObj) => void;
}) {
  const target =
    evidence.find((item) => String(item.id) === eid) ||
    evidence.find((item) => String(item.page_no) === page) ||
    null;
  return (
    <button
      type="button"
      className="dl-inline-cite"
      onClick={() => {
        if (target) onSelect(target);
      }}
      disabled={!target}
      title={`第 ${page} 页 · 证据 ${eid}${target ? "" : "（未在本次检索证据中）"}`}
    >
      {label}
    </button>
  );
}

export function Message({
  message,
  onSelectEvidence,
}: {
  message: AnyObj;
  onSelectEvidence: (evidence: AnyObj) => void;
}) {
  const isUser = message.role === "user";
  const evidence = asArray<AnyObj>(message.evidence);
  const annotated = useMemo(() => annotateCitations(String(message.answer || "")), [message.answer]);
  return (
    <div className={`dl-message ${isUser ? "user" : "assistant"}`}>
      {isUser ? <User size={18} /> : <Bot size={18} />}
      <div className="dl-message-body">
        {isUser ? (
          <p>{message.question}</p>
        ) : (
          <>
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              rehypePlugins={[rehypeRaw]}
              components={{
                cite: ({ node, children }) => {
                  const props = (node?.properties || {}) as Record<string, unknown>;
                  const page = String(props.dataPage ?? "");
                  const eid = String(props.dataEid ?? "");
                  if (!eid) return <>{children}</>;
                  return (
                    <CitationBadge
                      page={page}
                      eid={eid}
                      label={children}
                      evidence={evidence}
                      onSelect={onSelectEvidence}
                    />
                  );
                },
              }}
            >
              {annotated}
            </ReactMarkdown>
            {evidence.length ? <EvidenceList evidence={evidence} onSelect={onSelectEvidence} /> : null}
          </>
        )}
      </div>
    </div>
  );
}

function EvidenceList({
  evidence,
  onSelect,
}: {
  evidence: AnyObj[];
  onSelect: (evidence: AnyObj) => void;
}) {
  return (
    <div className="dl-evidence-list">
      <span className="dl-evidence-label">引用证据 {evidence.length} 条 · 点击查看</span>
      <div className="dl-evidence-chips">
        {evidence.map((item, index) => (
          <button
            key={String(item.id || index)}
            type="button"
            className="dl-evidence-chip"
            onClick={() => onSelect(item)}
            title="点击查看证据详情"
          >
            {item.document_filename ? `${String(item.document_filename).slice(0, 18)} · ` : ""}
            P{item.page_no || "-"} · {item.type || "evidence"}
          </button>
        ))}
      </div>
    </div>
  );
}
