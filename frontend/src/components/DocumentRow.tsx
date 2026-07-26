import { Eye, FileText, Loader2, Trash2 } from "lucide-react";
import type { DocumentRecord } from "../types";

export function DocumentRow({
  document,
  preparing,
  onPrepare,
  onDelete,
  onViewEvidence,
}: {
  document: DocumentRecord;
  preparing: boolean;
  onPrepare: () => void;
  onDelete: () => void;
  onViewEvidence: () => void;
}) {
  const ready = document.status === "ready";
  return (
    <div className="dl-doc-row">
      <FileText size={16} />
      <div>
        <strong>{document.filename}</strong>
        <span className={`dl-status ${ready ? "ready" : "pending"}`}>{document.status}</span>
      </div>
      {ready ? (
        <button className="dl-icon-btn evidence" onClick={onViewEvidence} title="查看证据 Evidence">
          <Eye size={14} />
        </button>
      ) : (
        <button className="dl-icon-text-btn" onClick={onPrepare} disabled={preparing}>
          {preparing ? <Loader2 size={14} className="nb-loading-spinner" /> : null}
          Analyze
        </button>
      )}
      <button className="dl-icon-btn" onClick={onDelete} title="Delete document">
        <Trash2 size={14} />
      </button>
    </div>
  );
}
