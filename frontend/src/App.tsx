import { useEffect, useState } from "react";
import { X, Settings } from "lucide-react";
import { NotebookLMLayout } from "./components/NotebookLMLayout";

export default function App() {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [apiKey, setApiKey] = useState(() => localStorage.getItem("doclens.apiKey") || "");
  const [provider, setProvider] = useState(() => localStorage.getItem("doclens.provider") || "qwen");
  const [ragBaseUrl, setRagBaseUrl] = useState(() => localStorage.getItem("doclens.ragBaseUrl") || "");
  const [visionBaseUrl, setVisionBaseUrl] = useState(() => localStorage.getItem("doclens.visionBaseUrl") || "");

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSettingsOpen(false);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    localStorage.setItem("doclens.provider", provider);
  }, [provider]);

  useEffect(() => {
    if (apiKey) {
      localStorage.setItem("doclens.apiKey", apiKey);
    } else {
      localStorage.removeItem("doclens.apiKey");
    }
  }, [apiKey]);

  useEffect(() => {
    if (ragBaseUrl) {
      localStorage.setItem("doclens.ragBaseUrl", ragBaseUrl);
    } else {
      localStorage.removeItem("doclens.ragBaseUrl");
    }
  }, [ragBaseUrl]);

  useEffect(() => {
    if (visionBaseUrl) {
      localStorage.setItem("doclens.visionBaseUrl", visionBaseUrl);
    } else {
      localStorage.removeItem("doclens.visionBaseUrl");
    }
  }, [visionBaseUrl]);

  return (
    <>
      <NotebookLMLayout
        apiKey={apiKey}
        provider={provider}
        ragBaseUrl={ragBaseUrl}
        visionBaseUrl={visionBaseUrl}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      {/* Settings Modal */}
      {settingsOpen && (
        <div
          className="nb-settings-overlay"
          onClick={(e) => {
            if (e.target === e.currentTarget) setSettingsOpen(false);
          }}
        >
          <div className="nb-settings-modal">
            <div className="nb-settings-header">
              <h2 className="nb-settings-title">
                <Settings size={18} style={{ marginRight: 8, opacity: 0.7 }} />
                Settings
              </h2>
              <button
                className="nb-icon-btn"
                onClick={() => setSettingsOpen(false)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="nb-settings-body">
              <div className="nb-field-group">
                <label className="nb-field-label">LLM Provider</label>
                <select
                  className="nb-field-select"
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                >
                  <option value="qwen">Qwen (通义千问)</option>
                  <option value="openai">OpenAI</option>
                  <option value="gemini">Gemini</option>
                </select>
              </div>
              <div className="nb-field-group">
                <label className="nb-field-label">API Key</label>
                <input
                  type="password"
                  className="nb-field-input"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="sk-..."
                />
                <span
                  style={{
                    fontSize: "0.7rem",
                    color: "var(--nb-text-muted)",
                    marginTop: 2,
                  }}
                >
                  Optional. Leave empty to use the backend default key.
                </span>
              </div>
              <div className="nb-field-group">
                <label className="nb-field-label">RAG URL</label>
                <input
                  type="url"
                  className="nb-field-input"
                  value={ragBaseUrl}
                  onChange={(e) => setRagBaseUrl(e.target.value)}
                  placeholder="https://api-inference.modelscope.cn/v1"
                />
                <span className="nb-field-hint">
                  Used for retrieval answers and embedding. Leave empty to use backend defaults.
                </span>
              </div>
              <div className="nb-field-group">
                <label className="nb-field-label">Multimodal URL</label>
                <input
                  type="url"
                  className="nb-field-input"
                  value={visionBaseUrl}
                  onChange={(e) => setVisionBaseUrl(e.target.value)}
                  placeholder="https://api-inference.modelscope.cn/v1"
                />
                <span className="nb-field-hint">
                  Used for page image understanding when documents are analyzed.
                </span>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
