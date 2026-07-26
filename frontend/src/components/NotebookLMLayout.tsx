import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart3,
  Bot,
  CheckCircle2,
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
} from "lucide-react";
import { api } from "../api";
import type { AnyObj, DocumentRecord, ProjectRecord } from "../types";
import { PROCESSING_STATUSES, errorText, messageId, sleep } from "../notebookConfig";
import { asArray } from "../utils";
import { ChatEvidenceModal } from "./ChatEvidenceModal";
import { Message } from "./ChatMessage";
import { DocumentRow } from "./DocumentRow";
import { EvaluationModal } from "./EvaluationModal";
import { EvidenceModal } from "./EvidenceModal";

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
