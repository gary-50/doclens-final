export type AnyObj = Record<string, any>;
export type RetrievalMode = "text" | "summary" | "multimodal";

export interface ProjectRecord extends AnyObj {
  id: string;
  name: string;
  description?: string;
  created_at?: string;
  updated_at?: string;
}

export interface DocumentRecord extends AnyObj {
  id: string;
  project_id: string;
  filename: string;
  status: string;
  page_count?: number;
}

export interface PageRecord extends AnyObj {
  id: string;
  document_id: string;
  page_no: number;
  image_url?: string | null;
  width?: number;
  height?: number;
  raw_text?: string;
  is_scanned?: boolean;
}

export interface EvidenceRecord extends AnyObj {
  id: string;
  document_id: string;
  page_id: string;
  page_no: number;
  type: string;
  title: string;
  content: string;
  bbox?: number[] | null;
  source?: string;
  model?: string;
  confidence?: number | null;
  metadata?: AnyObj;
  score?: number;
  image_url?: string | null;
  citation?: string;
}

export interface DocumentDetails extends AnyObj {
  document: DocumentRecord;
  pages: PageRecord[];
  evidence: EvidenceRecord[];
  counts?: Record<string, number>;
  job?: AnyObj | null;
  messages?: AnyObj[];
}
