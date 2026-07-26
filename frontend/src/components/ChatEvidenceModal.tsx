import type { CSSProperties } from "react";
import { Eye, X } from "lucide-react";
import type { AnyObj } from "../types";

function bboxStyle(bbox: unknown): CSSProperties | null {
  if (!Array.isArray(bbox) || bbox.length < 4) return null;
  const [x1, y1, x2, y2] = bbox.map((value) => Number(value));
  if ([x1, y1, x2, y2].some((value) => !Number.isFinite(value))) return null;
  const left = Math.max(0, Math.min(x1, x2));
  const top = Math.max(0, Math.min(y1, y2));
  const width = Math.abs(x2 - x1);
  const height = Math.abs(y2 - y1);
  if (width <= 0 || height <= 0) return null;
  return {
    left: `${left * 100}%`,
    top: `${top * 100}%`,
    width: `${Math.min(1 - left, width) * 100}%`,
    height: `${Math.min(1 - top, height) * 100}%`,
  };
}

export function ChatEvidenceModal({ evidence, onClose }: { evidence: AnyObj; onClose: () => void }) {
  const image = String(evidence.image_url || "");
  const box = bboxStyle(evidence.bbox);
  const title = String(evidence.document_filename || evidence.title || "证据详情");
  return (
    <div
      className="dl-modal-overlay"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="dl-modal dl-modal-evidence-single">
        <div className="dl-modal-header">
          <h2>
            <Eye size={18} />
            <span className="dl-modal-title-text">{title}</span>
          </h2>
          <button className="dl-icon-btn small" onClick={onClose} title="关闭">
            <X size={16} />
          </button>
        </div>
        <div className="dl-modal-body dl-ev-single-body">
          <div className="dl-ev-single-image">
            {image ? (
              <a className="dl-ev-single-frame" href={image} target="_blank" rel="noreferrer">
                <img src={image} alt={title} />
                {box ? <span className="dl-ev-bbox-overlay" style={box} /> : null}
              </a>
            ) : (
              <div className="dl-ev-noimg">无页面图像</div>
            )}
          </div>
          <div className="dl-ev-single-meta">
            <div className="dl-ev-card-top">
              <span className="dl-ev-type">{evidence.type || "evidence"}</span>
              <span className="dl-ev-page">第 {evidence.page_no ?? "-"} 页</span>
              {box ? <span className="dl-ev-bbox">bbox 已定位</span> : null}
              {evidence.source ? <span className="dl-ev-source">{evidence.source}</span> : null}
            </div>
            {evidence.title ? <div className="dl-ev-single-title">{evidence.title}</div> : null}
            {evidence.content ? <p className="dl-ev-single-content">{evidence.content}</p> : null}
            {evidence.citation ? <div className="dl-ev-card-citation">{evidence.citation}</div> : null}
          </div>
        </div>
      </div>
    </div>
  );
}
