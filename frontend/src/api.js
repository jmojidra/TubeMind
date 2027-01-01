const BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })

  let data = null
  const text = await response.text()
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = { detail: text }
    }
  }

  if (!response.ok) {
    const message =
      data?.detail || `Request failed with status ${response.status}`
    throw new Error(message)
  }

  return data
}

export function fetchHealth() {
  return request('/health')
}

export function fetchVideos() {
  return request('/videos')
}

export function indexVideo(payload) {
  return request('/videos/index', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function deleteVideo(videoId) {
  return request(`/videos/${encodeURIComponent(videoId)}`, {
    method: 'DELETE',
  })
}

export function askQuestion(payload) {
  return request('/chat', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function summarizeVideo(payload) {
  return request('/summarize', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}
