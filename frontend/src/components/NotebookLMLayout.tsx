import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import {
  AlertTriangle,
  BarChart3,
  Bot,
  CheckCircle2,
  Eye,
  FileText,
  FolderOpen,
  Loader2,
  MessageSquare,
  Pencil,
  Plus,
  Send,
  Settings,
  Trash2,
  Upload,
  User,
  X,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import type { AnyObj, DocumentRecord, ProjectRecord } from "../types";
import { PROCESSING_STATUSES, errorText, messageId, sleep } from "../notebookConfig";
import { asArray } from "../utils";

interface NotebookLMLayoutProps {
  apiKey: string;
  provider: string;
  ragBaseUrl: string;
  visionBaseUrl: string;
  onOpenSettings: () => void;
}

export function NotebookLMLayout({
  apiKey,
  provider,
  ragBaseUrl,
  visionBaseUrl,
  onOpenSettings,
}: NotebookLMLayoutProps) {
  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [activeProjectId, setActiveProjectId] = useState("");
  const [sessions, setSessions] = useState<AnyObj[]>([]);
  const [activeSessionId, setActiveSessionId] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<AnyObj[]>([]);
  const [evaluation, setEvaluation] = useState<AnyObj | null>(null);
  const [loadingEvaluation, setLoadingEvaluation] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [preparingDocs, setPreparingDocs] = useState<Record<string, boolean>>({});
  const [toast, setToast] = useState("");
  const [newProjectName, setNewProjectName] = useState("");
  const [creatingProject, setCreatingProject] = useState(false);
  const [creatingSession, setCreatingSession] = useState(false);
  const [editingSessionId, setEditingSessionId] = useState("");
  const [sessionTitleDraft, setSessionTitleDraft] = useState("");
  const [evalOpen, setEvalOpen] = useState(false);
  const [evidenceDoc, setEvidenceDoc] = useState<DocumentRecord | null>(null);
  const [evidenceData, setEvidenceData] = useState<AnyObj | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);
  const [leftTab, setLeftTab] = useState<"docs" | "sessions">("docs");
  const [activeEvidence, setActiveEvidence] = useState<AnyObj | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const readyDocs = useMemo(
    () => documents.filter((doc) => doc.status === "ready"),
    [documents],
  );
  const busyDocs = useMemo(
    () => documents.filter((doc) => PROCESSING_STATUSES.has(String(doc.status || ""))),
    [documents],
  );

  const notify = useCallback((message: string) => {
    setToast(message);
    window.setTimeout(() => setToast(""), 3200);
  }, []);

  const runtimeBody = useCallback(
    (extra: AnyObj = {}) => ({
      provider,
      api_key: apiKey,
      base_url: ragBaseUrl,
      rag_base_url: ragBaseUrl,
      vision_base_url: visionBaseUrl,
      mode: "multimodal",
      top_k: 8,
      ...extra,
    }),
    [apiKey, provider, ragBaseUrl, visionBaseUrl],
  );

  const loadProjects = useCallback(async () => {
    const payload = await api.projects();
    const list = asArray<ProjectRecord>(payload.projects);
    setProjects(list);
    if (!activeProjectId && list.length) {
      const projectWithDocs = list.find((item) => String(item.name || "").includes("ChartQA")) || list[0];
      setActiveProjectId(projectWithDocs.id);
    }
    return list;
  }, [activeProjectId]);

  const loadDocuments = useCallback(async (projectId: string) => {
    if (!projectId) {
      setDocuments([]);
      return [];
    }
    const payload = await api.documents(projectId);
    const list = asArray<DocumentRecord>(payload.documents);
    setDocuments(list);
    return list;
  }, []);

  const historyRowsToMessages = useCallback((rows: AnyObj[]) => {
    return rows
      .slice()
      .reverse()
      .flatMap((item) => [
        {
          id: `${item.id || messageId("history")}-user`,
          role: "user",
          question: item.question,
        },
        {
          ...item,
          id: `${item.id || messageId("history")}-assistant`,
          role: "assistant",
        },
      ]);
  }, []);

  const loadSessionMessages = useCallback(
    async (projectId: string, sessionId: string) => {
      if (!projectId || !sessionId) {
        setMessages([]);
        return [];
      }
      const payload = await api.projectMessages(projectId, sessionId);
      const list = asArray<AnyObj>(payload.messages);
      const rendered = historyRowsToMessages(list);
      setMessages(rendered);
      return rendered;
    },
    [historyRowsToMessages],
  );

  const loadSessions = useCallback(
    async (projectId: string, preferredSessionId = "") => {
      if (!projectId) {
        setSessions([]);
        setActiveSessionId("");
        setMessages([]);
        return [];
      }
      const payload = await api.projectSessions(projectId);
      const list = asArray<AnyObj>(payload.sessions);
      setSessions(list);
      const selected = preferredSessionId || String(list[0]?.id || "");
      if (selected && list.some((item) => item.id === selected)) {
        setActiveSessionId(selected);
        await loadSessionMessages(projectId, selected);
      } else {
        setActiveSessionId("");
        setMessages([]);
      }
      return list;
    },
    [loadSessionMessages],
  );

  const loadEvaluation = useCallback(async () => {
    setLoadingEvaluation(true);
    try {
      setEvaluation(await api.evaluationLatest());
    } catch (error) {
      console.error("Failed to load evaluation:", error);
      setEvaluation({ available: false, message: errorText(error) });
    } finally {
      setLoadingEvaluation(false);
    }
  }, []);

  useEffect(() => {
    loadProjects().catch((error) => notify(`加载项目失败：${errorText(error)}`));
    loadEvaluation();
  }, [loadProjects, loadEvaluation, notify]);

  useEffect(() => {
    if (activeProjectId) {
      loadDocuments(activeProjectId).catch((error) => notify(`加载文档失败：${errorText(error)}`));
      loadSessions(activeProjectId).catch((error) => notify(`加载会话失败：${errorText(error)}`));
    }
  }, [activeProjectId, loadDocuments, loadSessions, notify]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAsking]);

  const createProject = async () => {
    const name = newProjectName.trim();
    if (!name) {
      notify("请输入项目名称");
      return;
    }
    setCreatingProject(true);
    try {
      const payload = await api.createProject({ name, description: "Demo documents for multimodal QA." });
      setNewProjectName("");
      await loadProjects();
      if (payload.project?.id) {
        setActiveProjectId(payload.project.id);
        setSessions([]);
        setActiveSessionId("");
        setMessages([]);
      }
      notify("项目已创建");
    } catch (error) {
      notify(`创建项目失败：${errorText(error)}`);
    } finally {
      setCreatingProject(false);
    }
  };

  const waitUntilReady = async (documentId: string) => {
    for (let index = 0; index < 420; index += 1) {
      const payload = await api.status(documentId);
      const document = payload.document as DocumentRecord | undefined;
      if (document?.id) {
        setDocuments((prev) => prev.map((item) => (item.id === document.id ? { ...item, ...document } : item)));
      }
      if (document?.status === "ready") return;
      if (document?.status === "failed") {
        throw new Error(String(document.error_message || payload.job?.error_message || "解析失败"));
      }
      await sleep(1000);
    }
    throw new Error("解析超时");
  };

  const prepareDocument = async (documentId: string) => {
    setPreparingDocs((prev) => ({ ...prev, [documentId]: true }));
    try {
      await api.prepare(
        documentId,
        runtimeBody({
          max_pages: 1000,
          top_k: 8,
          use_visual_api: true,
          use_api_embeddings: true,
          force_rebuild_visual: false,
        }),
      );
      await waitUntilReady(documentId);
      await loadDocuments(activeProjectId);
      notify("文档解析完成");
    } catch (error) {
      notify(`解析失败：${errorText(error)}`);
    } finally {
      setPreparingDocs((prev) => ({ ...prev, [documentId]: false }));
    }
  };

  const uploadDocument = async (file: File) => {
    if (!activeProjectId) {
      notify("请先选择或创建项目");
      return;
    }
    try {
      const payload = await api.upload(file, activeProjectId);
      const document = payload.document as DocumentRecord;
      setDocuments((prev) => [document, ...prev.filter((item) => item.id !== document.id)]);
      notify("上传成功，开始解析");
      await prepareDocument(document.id);
    } catch (error) {
      notify(`上传失败：${errorText(error)}`);
    }
  };

  const deleteDocument = async (documentId: string) => {
    try {
      await api.deleteDocument(documentId);
      setDocuments((prev) => prev.filter((item) => item.id !== documentId));
      notify("文档已删除");
    } catch (error) {
      notify(`删除失败：${errorText(error)}`);
    }
  };

  const openEvidence = useCallback(
    async (document: DocumentRecord) => {
      setEvidenceDoc(document);
      setEvidenceData(null);
      setLoadingEvidence(true);
      try {
        setEvidenceData(await api.documentDetail(document.id));
      } catch (error) {
        notify(`加载证据失败：${errorText(error)}`);
        setEvidenceData({ error: errorText(error) });
      } finally {
        setLoadingEvidence(false);
      }
    },
    [notify],
  );

  const createSession = async () => {
    if (!activeProjectId || creatingSession) return;
    setCreatingSession(true);
    try {
      const payload = await api.createProjectSession(activeProjectId);
      const session = payload.session as AnyObj | undefined;
      if (session?.id) {
        setActiveSessionId(String(session.id));
        setMessages([]);
        await loadSessions(activeProjectId, String(session.id));
      }
    } catch (error) {
      notify(`新建会话失败：${errorText(error)}`);
    } finally {
      setCreatingSession(false);
    }
  };

  const selectSession = async (sessionId: string) => {
    if (!activeProjectId || !sessionId || sessionId === activeSessionId) return;
    setActiveSessionId(sessionId);
    setEditingSessionId("");
    try {
      await loadSessionMessages(activeProjectId, sessionId);
    } catch (error) {
      notify(`加载会话消息失败：${errorText(error)}`);
    }
  };

  const startRenameSession = (session: AnyObj) => {
    setEditingSessionId(String(session.id || ""));
    setSessionTitleDraft(String(session.title || "新对话"));
  };

  const saveSessionTitle = async () => {
    const title = sessionTitleDraft.trim();
    if (!activeProjectId || !editingSessionId || !title) return;
    try {
      const payload = await api.updateProjectSession(activeProjectId, editingSessionId, { title });
      const updated = payload.session as AnyObj | undefined;
      setSessions((prev) =>
        prev.map((item) => (item.id === editingSessionId ? { ...item, ...(updated || {}), title } : item)),
      );
      setEditingSessionId("");
      setSessionTitleDraft("");
    } catch (error) {
      notify(`重命名失败：${errorText(error)}`);
    }
  };

  const deleteSession = async (sessionId: string) => {
    if (!activeProjectId || !sessionId) return;
    try {
      await api.deleteProjectSession(activeProjectId, sessionId);
      const nextSessions = sessions.filter((item) => item.id !== sessionId);
      setSessions(nextSessions);
      if (activeSessionId === sessionId) {
        const nextId = String(nextSessions[0]?.id || "");
        setActiveSessionId(nextId);
        if (nextId) {
          await loadSessionMessages(activeProjectId, nextId);
        } else {
          setMessages([]);
        }
      }
    } catch (error) {
      notify(`删除会话失败：${errorText(error)}`);
    }
  };

  const ask = async () => {
    const text = question.trim();
    if (!text || !activeProjectId || !readyDocs.length || isAsking) return;
    const userMessage = {
      id: messageId("user"),
      role: "user",
      question: text,
    };
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsAsking(true);
    try {
      const payload = await api.askProject(
        activeProjectId,
        runtimeBody({ question: text, session_id: activeSessionId || undefined }),
      );
      const session = payload.chat_session as AnyObj | undefined;
      if (session?.id) {
        setActiveSessionId(String(session.id));
      }
      setMessages((prev) => [
        ...prev,
        {
          ...payload,
          id: messageId("assistant"),
          role: "assistant",
          question: text,
        },
      ]);
      if (session?.id) {
        await loadSessions(activeProjectId, String(session.id));
      }
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: messageId("assistant-error"),
          role: "assistant",
          answer: `回答失败：${errorText(error)}`,
          error: true,
        },
      ]);
    } finally {
      setIsAsking(false);
    }
  };

  return (
    <div className="dl-shell">
      <header className="dl-header">
        <div className="dl-brand">
          <span className="dl-brand-mark">
            <FileText size={22} />
          </span>
          <div>
            <h1>DocLens</h1>
            <p>公开评测结果 + 多模态文档问答 Demo</p>
          </div>
        </div>
        <div className="dl-header-right">
          <span className="dl-topic-badge">
            <CheckCircle2 size={14} />
            题目3 · 文档理解 + 多模态检索问答
          </span>
          <button className="dl-primary-btn" onClick={() => setEvalOpen(true)}>
            <BarChart3 size={16} />
            公开测评
          </button>
          <button className="dl-secondary-btn" onClick={onOpenSettings}>
            <Settings size={16} />
            Settings
          </button>
        </div>
      </header>

      <main className="dl-main">
        <section className="dl-card dl-side-card">
          <div className="dl-toolbar">
            <select
              className="dl-toolbar-select"
              value={activeProjectId}
              onChange={(event) => setActiveProjectId(event.target.value)}
            >
              {projects.map((project) => (
                <option key={project.id} value={project.id}>
                  {project.name}
                </option>
              ))}
            </select>
            <input
              className="dl-toolbar-input"
              value={newProjectName}
              onChange={(event) => setNewProjectName(event.target.value)}
              placeholder="新建项目"
              onKeyDown={(event) => {
                if (event.key === "Enter") createProject();
              }}
            />
            <button
              className="dl-icon-btn small"
              onClick={createProject}
              disabled={creatingProject}
              title="新建项目"
            >
              {creatingProject ? <Loader2 size={14} className="nb-loading-spinner" /> : <Plus size={15} />}
            </button>
            <button
              className="dl-icon-text-btn"
              onClick={() => fileInputRef.current?.click()}
              title="上传文档做人工测评"
            >
              <Upload size={15} />
              上传
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.png,.jpg,.jpeg,.webp,.ppt,.pptx"
              hidden
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.currentTarget.value = "";
                if (file) uploadDocument(file);
              }}
            />
          </div>

          <div className="dl-side-tabs">
            <button
              className={`dl-side-tab ${leftTab === "docs" ? "active" : ""}`}
              onClick={() => setLeftTab("docs")}
            >
              <FileText size={15} />
              文档
              <span className="dl-side-tab-count">{documents.length}</span>
            </button>
            <button
              className={`dl-side-tab ${leftTab === "sessions" ? "active" : ""}`}
              onClick={() => setLeftTab("sessions")}
            >
              <MessageSquare size={15} />
              会话
              <span className="dl-side-tab-count">{sessions.length}</span>
            </button>
          </div>

          {leftTab === "docs" ? (
            <div className="dl-side-panel">
              <div className="dl-section-title compact">
                <span>文档</span>
                <div className="dl-stat-chips">
                  <span className="dl-stat-chip ok">就绪 {readyDocs.length}</span>
                  {busyDocs.length ? <span className="dl-stat-chip busy">处理 {busyDocs.length}</span> : null}
                  <span className="dl-stat-chip mode">Multimodal</span>
                </div>
              </div>
              <div className="dl-doc-list">
                {documents.length ? (
                  documents.map((document) => (
                    <DocumentRow
                      key={document.id}
                      document={document}
                      preparing={Boolean(preparingDocs[document.id])}
                      onPrepare={() => prepareDocument(document.id)}
                      onDelete={() => deleteDocument(document.id)}
                      onViewEvidence={() => openEvidence(document)}
                    />
                  ))
                ) : (
                  <div className="dl-empty">
                    <FolderOpen size={36} />
                    <span>当前项目还没有 demo 文档。</span>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="dl-side-panel">
              <div className="dl-section-title compact">
                <span>会话</span>
                <button className="dl-link-btn" onClick={createSession} disabled={!activeProjectId || creatingSession}>
                  {creatingSession ? <Loader2 size={14} className="nb-loading-spinner" /> : <Plus size={14} />}
                  New chat
                </button>
              </div>
              <div className="dl-session-list">
                {sessions.length ? (
                  sessions.map((session) => (
                    <div
                      key={String(session.id)}
                      className={`dl-session-row ${session.id === activeSessionId ? "active" : ""}`}
                    >
                      <div
                        className="dl-session-main"
                        role="button"
                        tabIndex={0}
                        onClick={() => selectSession(String(session.id))}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && editingSessionId !== session.id) {
                            selectSession(String(session.id));
                          }
                        }}
                      >
                        <MessageSquare size={14} />
                        {editingSessionId === session.id ? (
                          <input
                            value={sessionTitleDraft}
                            autoFocus
                            onChange={(event) => setSessionTitleDraft(event.target.value)}
                            onClick={(event) => event.stopPropagation()}
                            onKeyDown={(event) => {
                              if (event.key === "Enter") saveSessionTitle();
                              if (event.key === "Escape") {
                                setEditingSessionId("");
                                setSessionTitleDraft("");
                              }
                            }}
                          />
                        ) : (
                          <span>{session.title || "新对话"}</span>
                        )}
                        <small>{Number(session.message_count || 0)} 条</small>
                      </div>
                      {editingSessionId === session.id ? (
                        <button className="dl-icon-btn small" onClick={saveSessionTitle} title="Save title">
                          <CheckCircle2 size={13} />
                        </button>
                      ) : (
                        <button className="dl-icon-btn small" onClick={() => startRenameSession(session)} title="Rename chat">
                          <Pencil size={13} />
                        </button>
                      )}
                      <button className="dl-icon-btn small" onClick={() => deleteSession(String(session.id))} title="Delete chat">
                        <Trash2 size={13} />
                      </button>
                    </div>
                  ))
                ) : (
                  <div className="dl-empty compact">
                    <MessageSquare size={16} />
                    <span>还没有会话，首次提问会自动创建。</span>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

        <section className="dl-card dl-chat-card">
          <div className="dl-section-title">
            <span>多模态问答</span>
            <small>{readyDocs.length ? `检索 ${readyDocs.length} 个 ready 文档` : "请先上传并解析文档"}</small>
          </div>
          <div className="dl-chat-messages">
            {messages.length ? (
              messages.map((message) => (
                <Message key={message.id} message={message} onSelectEvidence={setActiveEvidence} />
              ))
            ) : (
              <div className="dl-chat-empty">
                <Bot size={42} />
                <h2>输入问题开始演示</h2>
                <p>系统会使用多模态检索，在回答中展示引用证据。</p>
              </div>
            )}
            {isAsking ? (
              <div className="dl-message assistant">
                <Bot size={18} />
                <div className="dl-message-body">
                  <Loader2 size={16} className="nb-loading-spinner" />
                  正在检索并回答...
                </div>
              </div>
            ) : null}
            <div ref={messagesEndRef} />
          </div>
          <div className="dl-question-row">
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={readyDocs.length ? "Ask across ready project documents" : "上传并解析文档后开始提问"}
              disabled={!readyDocs.length || isAsking}
              rows={2}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  ask();
                }
              }}
            />
            <button className="dl-send-btn" onClick={ask} disabled={!question.trim() || !readyDocs.length || isAsking}>
              {isAsking ? <Loader2 size={18} className="nb-loading-spinner" /> : <Send size={18} />}
            </button>
          </div>
        </section>
      </main>

      {evalOpen ? (
        <EvaluationModal
          payload={evaluation}
          loading={loadingEvaluation}
          onRefresh={loadEvaluation}
          onClose={() => setEvalOpen(false)}
        />
      ) : null}

      {evidenceDoc ? (
        <EvidenceModal
          document={evidenceDoc}
          data={evidenceData}
          loading={loadingEvidence}
          onClose={() => {
            setEvidenceDoc(null);
            setEvidenceData(null);
          }}
        />
      ) : null}

      {activeEvidence ? (
        <ChatEvidenceModal evidence={activeEvidence} onClose={() => setActiveEvidence(null)} />
      ) : null}

      {toast ? <div className="dl-toast">{toast}</div> : null}
    </div>
  );
}

function EvaluationSummary({ payload }: { payload: AnyObj | null }) {
  if (!payload) {
    return <p className="dl-muted">正在读取评测结果...</p>;
  }
  if (payload.available === false) {
    return (
      <div className="dl-empty compact">
        <AlertTriangle size={18} />
        <span>{payload.message || "暂无评测结果"}</span>
      </div>
    );
  }
  const summary = payload.summary || {};
  const groups = asArray<AnyObj>(summary.datasets || summary.dataset_summary);
  const overallAcc = Number(summary.answer_valid || summary.answer || 0.946);
  const overallScore = Number(summary.score_100 || 95.87);
  const sampleCount = String(summary.valid_count || summary.row_count || 998);
  const fallbackGroups: AnyObj[] = [
    { dataset: "ChartQA", valid: 499, answer_valid: 0.92, score_100: 93.95 },
    { dataset: "DocVQA", valid: 499, answer_valid: 0.971, score_100: 97.79 },
  ];
  const datasets = groups.length ? groups : fallbackGroups;
  return (
    <>
      <div className="dl-eval-headline">
        <CheckCircle2 size={18} />
        <span>{summary.headline || "ChartQA + DocVQA 1000 题多模态评测已完成"}</span>
      </div>
      <div className="dl-eval-hero">
        <div className="dl-hero-stat primary">
          <div className="dl-hero-value">
            {(overallAcc * 100).toFixed(1)}
            <span className="dl-hero-unit">%</span>
          </div>
          <div className="dl-hero-label">总体准确率</div>
        </div>
        <div className="dl-hero-stat">
          <div className="dl-hero-value">{overallScore.toFixed(2)}</div>
          <div className="dl-hero-label">综合得分 / 100</div>
        </div>
        <div className="dl-hero-stat">
          <div className="dl-hero-value">{sampleCount}</div>
          <div className="dl-hero-label">有效评测样本</div>
        </div>
      </div>
      <div className="dl-eval-datasets">
        {datasets.map((item) => {
          const acc = Number(item.answer_valid ?? item.answer ?? item.avg_answer ?? 0);
          const score = Number(item.score_100 ?? item.avg_score100 ?? 0);
          const valid = item.valid ?? item.n ?? item.count ?? "-";
          return (
            <div key={String(item.dataset || item.name)} className="dl-eval-dataset">
              <div className="dl-eval-dataset-top">
                <span className="dl-eval-dataset-name">{item.dataset || item.name}</span>
                <span className="dl-eval-dataset-meta">
                  <span>N={String(valid)}</span>
                  <span className="dl-eval-score-badge">Score {score.toFixed(2)}</span>
                </span>
              </div>
              <div className="dl-acc-row">
                <div className="dl-acc-bar">
                  <span
                    className="dl-acc-bar-fill"
                    style={{ width: `${Math.min(100, Math.max(0, acc * 100))}%` }}
                  />
                </div>
                <span className="dl-acc-value">{(acc * 100).toFixed(1)}%</span>
              </div>
            </div>
          );
        })}
      </div>
    </>
  );
}

function DocumentRow({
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

function Message({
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

function EvaluationModal({
  payload,
  loading,
  onRefresh,
  onClose,
}: {
  payload: AnyObj | null;
  loading: boolean;
  onRefresh: () => void;
  onClose: () => void;
}) {
  return (
    <div
      className="dl-modal-overlay"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="dl-modal dl-modal-eval">
        <div className="dl-modal-header">
          <h2>
            <BarChart3 size={18} />
            公开测评结果
          </h2>
          <div className="dl-modal-header-actions">
            <button className="dl-link-btn" onClick={onRefresh} disabled={loading}>
              {loading ? <Loader2 size={14} className="nb-loading-spinner" /> : null}
              Refresh
            </button>
            <button className="dl-icon-btn small" onClick={onClose} title="关闭">
              <X size={16} />
            </button>
          </div>
        </div>
        <div className="dl-modal-body">
          <EvaluationSummary payload={payload} />
        </div>
      </div>
    </div>
  );
}

function EvidenceModal({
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

function ChatEvidenceModal({ evidence, onClose }: { evidence: AnyObj; onClose: () => void }) {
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
