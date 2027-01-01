import { Bot, ExternalLink, Sparkles } from 'lucide-react'

function renderInline(text) {
  const parts = []
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g
  let lastIndex = 0
  let match

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index))
    }
    const token = match[0]
    if (token.startsWith('**')) {
      parts.push(<strong key={match.index}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('`')) {
      parts.push(<code key={match.index}>{token.slice(1, -1)}</code>)
    }
    lastIndex = tokenRe.lastIndex
  }
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex))
  }
  return parts
}

function FormattedText({ text }) {
  const lines = String(text || '').split(/\r?\n/)
  const blocks = []
  let listItems = []

  const flushList = (key) => {
    if (listItems.length > 0) {
      blocks.push(
        <ul key={`ul-${key}`}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInline(item)}</li>
          ))}
        </ul>,
      )
      listItems = []
    }
  }

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim()
    if (!line) {
      flushList(idx)
      return
    }
    const bulletMatch = line.match(/^[-*•]\s+(.*)$/)
    if (bulletMatch) {
      listItems.push(bulletMatch[1])
    } else {
      flushList(idx)
      blocks.push(<p key={`p-${idx}`}>{renderInline(line)}</p>)
    }
  })
  flushList('end')

  return <div className="prose">{blocks}</div>
}

export function ChatMessage({ message }) {
  if (message.role === 'user') {
    return (
      <article className="msg user">
        <div className="msg-body">
          <div className="msg-bubble">{message.content}</div>
        </div>
      </article>
    )
  }

  const hasSources = Array.isArray(message.sources) && message.sources.length > 0
  const hasThinking = Boolean(message.thinking)

  return (
    <article className={`msg assistant ${message.isError ? 'is-error' : ''}`}>
      <div className="msg-avatar" aria-hidden="true">
        <Bot size={16} />
      </div>
      <div className="msg-body">
        <div className="msg-bubble">
          {message.kind === 'summary' && (
            <span className="msg-badge">
              <Sparkles size={12} aria-hidden="true" />
              Map-reduce summary ({message.sectionsCovered} section
              {message.sectionsCovered === 1 ? '' : 's'}
              {message.sampled ? ', sampled' : ''})
            </span>
          )}
          <FormattedText text={message.content} />
        </div>

        {(hasThinking || hasSources) && (
          <div className="msg-disclosures">
            {hasThinking && (
              <details className="disclosure">
                <summary>Model reasoning</summary>
                <div className="disclosure-body">
                  <p className="thinking-text">{message.thinking}</p>
                </div>
              </details>
            )}

            {hasSources && (
              <details className="disclosure">
                <summary>Sources ({message.sources.length} excerpts)</summary>
                <div className="disclosure-body">
                  <ul className="source-list">
                    {message.sources.map((src) => (
                      <li key={src.index} className="source-item">
                        <div className="source-head">
                          <span className="source-label">Excerpt {src.index}</span>
                          <a
                            className="source-link"
                            href={src.url}
                            target="_blank"
                            rel="noreferrer"
                          >
                            {src.timestamp_label}
                            <ExternalLink size={12} aria-hidden="true" />
                          </a>
                        </div>
                        <p className="source-excerpt">{src.content}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              </details>
            )}
          </div>
        )}

        {message.model && !message.isError && (
          <div className="msg-meta">
            <span>{message.model}</span>
            {message.searchType && (
              <span>
                {message.searchType.toUpperCase()} · top {message.topK}
              </span>
            )}
          </div>
        )}
      </div>
    </article>
  )
}
