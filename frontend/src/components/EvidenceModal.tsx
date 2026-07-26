import { AlertTriangle, FileText, FolderOpen, Loader2, X } from "lucide-react";
import type { AnyObj, DocumentRecord } from "../types";
import { asArray } from "../utils";

export function EvidenceModal({
  document,
  data,
  loading,
  onClose,
}: {
  document: DocumentRecord;
  data: AnyObj | null;
  loading: boolean;
  onClose: () => void;
}) {
  const evidence = asArray<AnyObj>(data?.evidence);
  const pages = asArray<AnyObj>(data?.pages);
  const counts = (data?.counts || {}) as Record<string, number>;
  const pageImages = pages
    .map((page, index) => ({
      key: String(page.id || index),
      pageNo: page.page_no ?? index + 1,
      url: String(page.image_url || ""),
    }))
    .filter((page) => page.url);
  const fallbackImage = String(evidence[0]?.image_url || "");
  const galleryPages = pageImages.length
    ? pageImages
    : fallbackImage
      ? [{ key: "fallback", pageNo: evidence[0]?.page_no ?? 1, url: fallbackImage }]
      : [];
  return (
    <div
      className="dl-modal-overlay"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="dl-modal dl-modal-evidence">
        <div className="dl-modal-header">
          <h2>
            <FileText size={18} />
            <span className="dl-modal-title-text">{document.filename}</span>
          </h2>
          <button className="dl-icon-btn small" onClick={onClose} title="关闭">
            <X size={16} />
          </button>
        </div>

        {evidence.length ? (
          <div className="dl-ev-counts">
            <span className="dl-ev-count-chip total">证据 {evidence.length}</span>
            {Object.entries(counts).map(([type, n]) => (
              <span key={type} className="dl-ev-count-chip">
                {type} · {n}
              </span>
            ))}
          </div>
        ) : null}

        <div className="dl-modal-body dl-ev-body">
          {loading ? (
            <div className="dl-empty">
              <Loader2 size={28} className="nb-loading-spinner" />
              <span>正在加载证据...</span>
            </div>
          ) : data?.error ? (
            <div className="dl-empty">
              <AlertTriangle size={28} />
              <span>{String(data.error)}</span>
            </div>
          ) : evidence.length ? (
            <div className="dl-ev-layout">
              <div className="dl-ev-pages">
                <div className="dl-ev-pages-head">
                  <span>全文预览</span>
                  <small>{galleryPages.length} 页</small>
                </div>
                {galleryPages.length ? (
                  galleryPages.map((page) => (
                    <figure key={page.key} className="dl-ev-page-item">
                      <figcaption>第 {page.pageNo} 页</figcaption>
                      <a href={page.url} target="_blank" rel="noreferrer">
                        <img
                          src={page.url}
                          loading="lazy"
                          alt={`${document.filename} 第 ${page.pageNo} 页`}
                        />
                      </a>
                    </figure>
                  ))
                ) : (
                  <div className="dl-ev-noimg">无页面图像</div>
                )}
              </div>
              <div className="dl-ev-list">
                {evidence.map((item, index) => (
                  <EvidenceCard key={String(item.id || index)} evidence={item} />
                ))}
              </div>
            </div>
          ) : (
            <div className="dl-empty">
              <FolderOpen size={28} />
              <span>该文档暂无证据，可能尚未完成解析。</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function EvidenceCard({ evidence }: { evidence: AnyObj }) {
  const bbox = Array.isArray(evidence.bbox) ? evidence.bbox : null;
  return (
    <div className="dl-ev-card">
      <div className="dl-ev-card-top">
        <span className="dl-ev-type">{evidence.type || "evidence"}</span>
        <span className="dl-ev-page">第 {evidence.page_no ?? "-"} 页</span>
        {bbox ? <span className="dl-ev-bbox">bbox</span> : null}
        {evidence.source ? <span className="dl-ev-source">{evidence.source}</span> : null}
      </div>
      {evidence.title ? <div className="dl-ev-card-title">{evidence.title}</div> : null}
      {evidence.content ? <p className="dl-ev-card-content">{evidence.content}</p> : null}
      {evidence.citation ? <div className="dl-ev-card-citation">{evidence.citation}</div> : null}
    </div>
  );
}
