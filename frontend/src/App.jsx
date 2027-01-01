import { useEffect, useMemo, useRef, useState } from 'react'
import { ExternalLink, Loader2, Menu, Send, Sparkles } from 'lucide-react'
import {
  askQuestion,
  deleteVideo,
  fetchHealth,
  fetchVideos,
  indexVideo,
  summarizeVideo,
} from './api'
import { ChatMessage } from './components/ChatMessage'
import { Sidebar } from './components/Sidebar'

const STARTER_PROMPTS = [
  'Is nuclear fusion discussed in this video? If yes, what was discussed?',
  'What are the main ideas the speaker emphasizes?',
  'Who are the key people or projects mentioned?',
]

const DEFAULT_SETTINGS = {
  embedModel: 'mxbai-embed-large:latest',
  llmModel: 'qwen3:1.7b',
  searchType: 'mmr',
  topK: 4,
  temperature: 0.2,
  reasoning: false,
  chunkSize: 1000,
  chunkOverlap: 150,
}

function getInitialTheme() {
  const saved = localStorage.getItem('transcriptlab-theme')
  if (saved === 'light' || saved === 'dark' || saved === 'system') {
    return saved
  }
  return 'system'
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [videos, setVideos] = useState([])
  const [activeVideoId, setActiveVideoId] = useState(null)
  const [chatsByVideo, setChatsByVideo] = useState({})
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)

  const [question, setQuestion] = useState('')
  const [indexing, setIndexing] = useState(false)
  const [indexError, setIndexError] = useState('')
  const [sending, setSending] = useState(false)
  const [summarizing, setSummarizing] = useState(false)
  const [statusMessage, setStatusMessage] = useState('')

  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [theme, setTheme] = useState(getInitialTheme)

  const messagesEndRef = useRef(null)
  const textareaRef = useRef(null)

  const activeVideo = useMemo(
    () => videos.find((v) => v.video_id === activeVideoId) || null,
    [videos, activeVideoId],
  )
  const messages = activeVideoId ? chatsByVideo[activeVideoId] || [] : []
  const busy = sending || summarizing

  // Sync optional manual theme override to <html>
  useEffect(() => {
    const root = document.documentElement
    if (theme === 'system') {
      root.removeAttribute('data-theme')
    } else {
      root.setAttribute('data-theme', theme)
    }
    localStorage.setItem('transcriptlab-theme', theme)
  }, [theme])

  // Initial load
  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const [h, v] = await Promise.all([fetchHealth(), fetchVideos()])
        if (cancelled) return
        setHealth(h)
        setVideos(v.videos || [])
        if (h?.defaults) {
          setSettings((prev) => ({
            ...prev,
            embedModel: h.defaults.embed_model || prev.embedModel,
            llmModel: h.defaults.llm_model || prev.llmModel,
          }))
        }
        if (v.videos?.length > 0) {
          setActiveVideoId(v.videos[0].video_id)
        }
      } catch (err) {
        if (!cancelled) {
          setIndexError(
            `Cannot reach FastAPI backend. Start it with: uv run uvicorn rag_with_langchain.api:app --reload (${err.message})`,
          )
        }
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [])

  // Auto-scroll when messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, busy])

  const appendMessage = (videoId, msg) => {
    setChatsByVideo((prev) => ({
      ...prev,
      [videoId]: [...(prev[videoId] || []), { id: crypto.randomUUID(), ...msg }],
    }))
  }

  const handleSettingsChange = (patch) => {
    setSettings((prev) => ({ ...prev, ...patch }))
  }

  const handleCycleTheme = () => {
    setTheme((prev) => (prev === 'system' ? 'dark' : prev === 'dark' ? 'light' : 'system'))
  }

  const handleIndexVideo = async (payload) => {
    setIndexing(true)
    setIndexError('')
    setStatusMessage('Indexing YouTube transcript…')
    try {
      const meta = await indexVideo(payload)
      setVideos((prev) => {
        const rest = prev.filter((item) => item.video_id !== meta.video_id)
        return [meta, ...rest]
      })
      setActiveVideoId(meta.video_id)
      setSidebarOpen(false)
      setStatusMessage(
        meta.cached
          ? `Loaded cached video ${meta.video_id}.`
          : `Indexed ${meta.video_id} (${meta.chunk_count} chunks).`,
      )
      textareaRef.current?.focus()
      return true
    } catch (err) {
      setIndexError(err.message)
      setStatusMessage(`Indexing failed: ${err.message}`)
      return false
    } finally {
      setIndexing(false)
    }
  }

  const handleDeleteVideo = async (videoId) => {
    try {
      await deleteVideo(videoId)
      setVideos((prev) => prev.filter((v) => v.video_id !== videoId))
      setChatsByVideo((prev) => {
        const next = { ...prev }
        delete next[videoId]
        return next
      })
      if (activeVideoId === videoId) {
        const remaining = videos.filter((v) => v.video_id !== videoId)
        setActiveVideoId(remaining[0]?.video_id || null)
      }
      setStatusMessage(`Deleted cached index for ${videoId}.`)
    } catch (err) {
      setIndexError(err.message)
    }
  }

  const sendQuestion = async (rawText) => {
    const clean = rawText.trim()
    if (!clean || !activeVideoId || busy) return

    setQuestion('')
    appendMessage(activeVideoId, { role: 'user', content: clean })
    setSending(true)
    setStatusMessage('Generating answer from transcript excerpts…')

    try {
      const res = await askQuestion({
        video_id: activeVideoId,
        question: clean,
        llm_model: settings.llmModel,
        search_type: settings.searchType,
        top_k: settings.topK,
        temperature: settings.temperature,
        reasoning: settings.reasoning,
      })
      appendMessage(activeVideoId, {
        role: 'assistant',
        content: res.answer,
        thinking: res.thinking,
        sources: res.sources,
        model: res.model,
        searchType: res.search_type,
        topK: res.top_k,
      })
      setStatusMessage('Answer received.')
    } catch (err) {
      appendMessage(activeVideoId, {
        role: 'assistant',
        content: err.message,
        isError: true,
      })
      setStatusMessage(`Error: ${err.message}`)
    } finally {
      setSending(false)
      textareaRef.current?.focus()
    }
  }

  const handleSummarize = async () => {
    if (!activeVideoId || busy) return
    appendMessage(activeVideoId, {
      role: 'user',
      content: 'Summarize this video.',
    })
    setSummarizing(true)
    setStatusMessage('Summarizing video transcript via map-reduce…')

    try {
      const res = await summarizeVideo({
        video_id: activeVideoId,
        llm_model: settings.llmModel,
        temperature: settings.temperature,
        reasoning: settings.reasoning,
      })
      appendMessage(activeVideoId, {
        role: 'assistant',
        kind: 'summary',
        content: res.summary,
        thinking: res.thinking,
        model: res.model,
        sectionsCovered: res.sections_covered,
        sampled: res.sampled,
      })
      setStatusMessage('Video summary ready.')
    } catch (err) {
      appendMessage(activeVideoId, {
        role: 'assistant',
        content: err.message,
        isError: true,
      })
      setStatusMessage(`Error: ${err.message}`)
    } finally {
      setSummarizing(false)
    }
  }

  const handleFormSubmit = (e) => {
    e.preventDefault()
    sendQuestion(question)
  }

  const handleTextareaKeyDown = (e) => {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendQuestion(question)
    }
  }

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${sidebarOpen ? 'open' : ''}`}
        onClick={() => setSidebarOpen(false)}
        aria-hidden="true"
      />

      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        videos={videos}
        activeVideoId={activeVideoId}
        onSelectVideo={(id) => {
          setActiveVideoId(id)
          setSidebarOpen(false)
        }}
        onIndexVideo={handleIndexVideo}
        onDeleteVideo={handleDeleteVideo}
        indexing={indexing}
        indexError={indexError}
        health={health}
        settings={settings}
        onSettingsChange={handleSettingsChange}
        theme={theme}
        onCycleTheme={handleCycleTheme}
      />

      <main className="main-pane">
        <header className="top-bar">
          <div className="top-bar-left">
            <button
              type="button"
              className="btn-icon mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={20} />
            </button>

            {activeVideo ? (
              <div className="active-video-bar">
                <img
                  src={activeVideo.thumbnail_url}
                  alt=""
                  className="active-video-thumb"
                />
                <div>
                  <p className="active-video-title">
                    <a
                      href={activeVideo.youtube_url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {activeVideo.video_id}
                      <ExternalLink size={13} aria-hidden="true" />
                    </a>
                  </p>
                  <p className="active-video-sub">
                    {activeVideo.chunk_count} chunks · {activeVideo.duration_label} ·{' '}
                    {activeVideo.language}
                  </p>
                </div>
              </div>
            ) : (
              <div>
                <p className="active-video-title">YouTube Transcript Chat</p>
                <p className="active-video-sub">Load a video from the sidebar to begin</p>
              </div>
            )}
          </div>

          {activeVideo && (
            <div className="top-bar-actions">
              <button
                type="button"
                className="btn-secondary"
                onClick={handleSummarize}
                disabled={busy}
              >
                {summarizing ? (
                  <>
                    <Loader2 size={15} className="spin" aria-hidden="true" />
                    Summarizing…
                  </>
                ) : (
                  <>
                    <Sparkles size={15} aria-hidden="true" />
                    Summarize
                  </>
                )}
              </button>
            </div>
          )}
        </header>

        <div className="chat-scroll scroller" aria-label="Conversation">
          <div className="chat-container">
            {!activeVideo ? (
              <section className="welcome-card">
                <h2>Ask anything about a YouTube video</h2>
                <p>
                  Paste a YouTube link or video ID in the sidebar to fetch its transcript,
                  chunk it with timestamps, and index it locally in FAISS using Ollama.
                </p>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={indexing}
                  onClick={() =>
                    handleIndexVideo({
                      url_or_id: 'Gfr50f6ZBvo',
                      embed_model: settings.embedModel,
                      chunk_size: settings.chunkSize,
                      chunk_overlap: settings.chunkOverlap,
                      force_reindex: false,
                    })
                  }
                >
                  {indexing ? (
                    <>
                      <Loader2 size={15} className="spin" aria-hidden="true" />
                      Indexing Gfr50f6ZBvo…
                    </>
                  ) : (
                    'Try default video (Gfr50f6ZBvo)'
                  )}
                </button>
              </section>
            ) : messages.length === 0 ? (
              <section className="welcome-card">
                <h2>Ready to chat with {activeVideo.video_id}</h2>
                <p>
                  Answers are grounded strictly in retrieved transcript excerpts with
                  clickable YouTube timestamps. Use <strong>Summarize</strong> in the top
                  bar for a full map-reduce overview.
                </p>
                <div className="starter-grid">
                  {STARTER_PROMPTS.map((promptText) => (
                    <button
                      key={promptText}
                      type="button"
                      className="starter-chip"
                      onClick={() => sendQuestion(promptText)}
                    >
                      {promptText}
                    </button>
                  ))}
                </div>
              </section>
            ) : (
              messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
            )}

            {busy && (
              <div className="msg assistant" aria-hidden="true">
                <div className="msg-avatar">
                  <Loader2 size={16} className="spin" />
                </div>
                <div className="msg-body">
                  <div className="msg-bubble" style={{ color: 'var(--text-muted)' }}>
                    {summarizing
                      ? 'Reading transcript sections and building summary…'
                      : 'Retrieving excerpts and generating answer…'}
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </div>

        <div className="composer-wrap">
          <form className="composer-form" onSubmit={handleFormSubmit}>
            <div className="composer-input-wrap">
              <label htmlFor="chat-question" className="visually-hidden">
                Ask a question about the video transcript
              </label>
              <textarea
                id="chat-question"
                ref={textareaRef}
                className="chat-textarea"
                rows={1}
                placeholder={
                  activeVideo
                    ? `Ask a question about ${activeVideo.video_id}…`
                    : 'Index or select a video first…'
                }
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleTextareaKeyDown}
                disabled={!activeVideo || busy}
              />
            </div>
            <button
              type="submit"
              className="btn-primary composer-send"
              disabled={!activeVideo || busy || !question.trim()}
              aria-label="Send question"
            >
              <Send size={16} aria-hidden="true" />
            </button>
          </form>
          <div className="composer-hint">
            <span>Enter to send · Shift+Enter for newline</span>
            <span>
              {settings.llmModel} · {settings.searchType.toUpperCase()} k={settings.topK}
            </span>
          </div>
        </div>

        <div className="visually-hidden" aria-live="polite" role="status">
          {statusMessage}
        </div>
      </main>
    </div>
  )
}
