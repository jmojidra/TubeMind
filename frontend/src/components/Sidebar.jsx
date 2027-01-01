import { useId, useState } from 'react'
import {
  Loader2,
  Moon,
  Plus,
  RefreshCw,
  Sun,
  Trash2,
  Video,
  X,
} from 'lucide-react'

export function Sidebar({
  isOpen,
  onClose,
  videos,
  activeVideoId,
  onSelectVideo,
  onIndexVideo,
  onDeleteVideo,
  indexing,
  indexError,
  health,
  settings,
  onSettingsChange,
  theme,
  onCycleTheme,
}) {
  const [urlInput, setUrlInput] = useState('')
  const [forceReindex, setForceReindex] = useState(false)
  const [urlInvalid, setUrlInvalid] = useState(false)

  const urlId = useId()
  const urlHintId = useId()
  const urlErrorId = useId()
  const embedId = useId()
  const llmId = useId()
  const topKId = useId()
  const tempId = useId()
  const chunkSizeId = useId()
  const chunkOverlapId = useId()

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmed = urlInput.trim()
    if (!trimmed) {
      setUrlInvalid(true)
      e.currentTarget.querySelector(`#${CSS.escape(urlId)}`)?.focus()
      return
    }
    setUrlInvalid(false)
    const ok = await onIndexVideo({
      url_or_id: trimmed,
      embed_model: settings.embedModel,
      chunk_size: settings.chunkSize,
      chunk_overlap: settings.chunkOverlap,
      force_reindex: forceReindex,
    })
    if (ok) {
      setUrlInput('')
      setForceReindex(false)
    }
  }

  const embedModels = health?.embed_models || [settings.embedModel]
  const llmModels = health?.llm_models || [settings.llmModel]

  return (
    <aside className={`sidebar ${isOpen ? 'open' : ''}`} aria-label="Videos and settings">
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <Video size={17} />
          </div>
          <div>
            <h1 className="brand-title">TranscriptLab</h1>
            <p className="brand-subtitle">Local YouTube RAG</p>
          </div>
        </div>
        <button
          type="button"
          className="btn-icon mobile-menu-btn"
          onClick={onClose}
          aria-label="Close sidebar"
        >
          <X size={18} />
        </button>
      </div>

      <div className="sidebar-scroll scroller">
        <section aria-labelledby="load-video-heading">
          <h2 id="load-video-heading" className="section-label">
            Load Video
          </h2>
          <form onSubmit={handleSubmit} noValidate>
            <div className="field">
              <label htmlFor={urlId}>YouTube URL or video ID</label>
              <span id={urlHintId} className="field-hint">
                e.g. <code>Gfr50f6ZBvo</code> or full watch URL
              </span>
              <input
                id={urlId}
                name="video_url"
                type="text"
                className="text-input"
                placeholder="https://youtu.be/Gfr50f6ZBvo"
                value={urlInput}
                onChange={(e) => {
                  setUrlInput(e.target.value)
                  if (urlInvalid && e.target.value.trim()) setUrlInvalid(false)
                }}
                onBlur={() => {
                  if (urlInput.length > 0 && !urlInput.trim()) setUrlInvalid(true)
                }}
                required
                aria-invalid={urlInvalid ? 'true' : 'false'}
                aria-describedby={urlInvalid ? `${urlHintId} ${urlErrorId}` : urlHintId}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck="false"
                enterKeyHint="go"
              />
              <span id={urlErrorId} className="field-error">
                Enter a YouTube URL or 11-character video ID.
              </span>
            </div>

            <label className="checkbox-row" style={{ marginBlockEnd: '0.75rem' }}>
              <input
                type="checkbox"
                checked={forceReindex}
                onChange={(e) => setForceReindex(e.target.checked)}
              />
              <span>Force re-index (skip local cache)</span>
            </label>

            <button type="submit" className="btn-primary" disabled={indexing}>
              {indexing ? (
                <>
                  <Loader2 size={16} className="spin" aria-hidden="true" />
                  Indexing transcript…
                </>
              ) : (
                <>
                  {forceReindex ? (
                    <RefreshCw size={15} aria-hidden="true" />
                  ) : (
                    <Plus size={16} aria-hidden="true" />
                  )}
                  Index &amp; Open
                </>
              )}
            </button>

            {indexError && (
              <p className="inline-error" role="alert">
                {indexError}
              </p>
            )}
          </form>
        </section>

        <section aria-labelledby="library-heading">
          <h2 id="library-heading" className="section-label">
            Indexed Videos ({videos.length})
          </h2>
          {videos.length === 0 ? (
            <p className="empty-list">
              No cached videos yet. Paste a YouTube ID like <code>Gfr50f6ZBvo</code> above to
              build its FAISS index.
            </p>
          ) : (
            <ul className="video-list">
              {videos.map((v) => {
                const isActive = v.video_id === activeVideoId
                return (
                  <li key={v.video_id} className={`video-item ${isActive ? 'active' : ''}`}>
                    <button
                      type="button"
                      className="video-select-btn"
                      onClick={() => onSelectVideo(v.video_id)}
                      aria-current={isActive ? 'true' : undefined}
                    >
                      <img
                        src={v.thumbnail_url}
                        alt=""
                        className="video-thumb"
                        loading="lazy"
                      />
                      <span className="video-meta">
                        <span className="video-id">{v.video_id}</span>
                        <span className="video-sub">
                          {v.chunk_count} chunks · {v.duration_label}
                        </span>
                      </span>
                    </button>
                    <button
                      type="button"
                      className="btn-icon danger"
                      aria-label={`Remove cached index for ${v.video_id}`}
                      onClick={() => onDeleteVideo(v.video_id)}
                      title="Delete cached index"
                    >
                      <Trash2 size={15} />
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </section>

        <section aria-label="RAG Settings">
          <details className="disclosure">
            <summary>Model &amp; Retrieval Settings</summary>
            <div className="disclosure-body">
              <div className="field">
                <label htmlFor={llmId}>Chat model (Ollama)</label>
                <select
                  id={llmId}
                  className="select-input"
                  value={settings.llmModel}
                  onChange={(e) => onSettingsChange({ llmModel: e.target.value })}
                >
                  {!llmModels.includes(settings.llmModel) && (
                    <option value={settings.llmModel}>{settings.llmModel}</option>
                  )}
                  {llmModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor={embedId}>Embedding model</label>
                <select
                  id={embedId}
                  className="select-input"
                  value={settings.embedModel}
                  onChange={(e) => onSettingsChange({ embedModel: e.target.value })}
                >
                  {!embedModels.includes(settings.embedModel) && (
                    <option value={settings.embedModel}>{settings.embedModel}</option>
                  )}
                  {embedModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <fieldset className="radio-group">
                <legend>Search type</legend>
                <div className="radio-options">
                  <label className="radio-option">
                    <input
                      type="radio"
                      name="search_type"
                      value="mmr"
                      checked={settings.searchType === 'mmr'}
                      onChange={() => onSettingsChange({ searchType: 'mmr' })}
                    />
                    MMR (diverse)
                  </label>
                  <label className="radio-option">
                    <input
                      type="radio"
                      name="search_type"
                      value="similarity"
                      checked={settings.searchType === 'similarity'}
                      onChange={() => onSettingsChange({ searchType: 'similarity' })}
                    />
                    Similarity
                  </label>
                </div>
              </fieldset>

              <div className="field">
                <div className="range-row">
                  <label htmlFor={topKId}>Retrieved chunks (k)</label>
                  <span>{settings.topK}</span>
                </div>
                <input
                  id={topKId}
                  type="range"
                  min={1}
                  max={10}
                  step={1}
                  className="range-input"
                  value={settings.topK}
                  onChange={(e) => onSettingsChange({ topK: Number(e.target.value) })}
                />
              </div>

              <div className="field">
                <div className="range-row">
                  <label htmlFor={tempId}>Temperature</label>
                  <span>{settings.temperature.toFixed(1)}</span>
                </div>
                <input
                  id={tempId}
                  type="range"
                  min={0}
                  max={1}
                  step={0.1}
                  className="range-input"
                  value={settings.temperature}
                  onChange={(e) => onSettingsChange({ temperature: Number(e.target.value) })}
                />
              </div>

              <label className="checkbox-row" style={{ marginBlockEnd: '0.85rem' }}>
                <input
                  type="checkbox"
                  checked={settings.reasoning}
                  onChange={(e) => onSettingsChange({ reasoning: e.target.checked })}
                />
                <span>Show model reasoning (slower)</span>
              </label>

              <div className="field">
                <div className="range-row">
                  <label htmlFor={chunkSizeId}>Chunk size (chars)</label>
                  <span>{settings.chunkSize}</span>
                </div>
                <input
                  id={chunkSizeId}
                  type="range"
                  min={400}
                  max={2000}
                  step={100}
                  className="range-input"
                  value={settings.chunkSize}
                  onChange={(e) => onSettingsChange({ chunkSize: Number(e.target.value) })}
                />
              </div>

              <div className="field" style={{ marginBlockEnd: 0 }}>
                <div className="range-row">
                  <label htmlFor={chunkOverlapId}>Chunk overlap (chars)</label>
                  <span>{settings.chunkOverlap}</span>
                </div>
                <input
                  id={chunkOverlapId}
                  type="range"
                  min={0}
                  max={400}
                  step={50}
                  className="range-input"
                  value={settings.chunkOverlap}
                  onChange={(e) => onSettingsChange({ chunkOverlap: Number(e.target.value) })}
                />
              </div>
            </div>
          </details>
        </section>
      </div>

      <div className="sidebar-footer">
        <div className="status-dot-row">
          <span
            className={`status-dot ${health?.ollama_online ? 'online' : ''}`}
            aria-hidden="true"
          />
          <span>
            {health == null
              ? 'Checking backend…'
              : health.ollama_online
                ? 'Ollama connected'
                : 'Ollama offline'}
          </span>
        </div>
        <button
          type="button"
          className="btn-icon"
          onClick={onCycleTheme}
          title={`Theme: ${theme} (click to switch)`}
          aria-label={`Switch theme, current theme is ${theme}`}
        >
          {theme === 'dark' ? <Moon size={16} /> : <Sun size={16} />}
        </button>
      </div>
    </aside>
  )
}
