export type Snapshot = {
  messages: { role: string; content: string }[]
  profile: string
  progress: { date: string; weight: number }[]
  choices: string[]
  logs: string[]
  tokens: {
    input: number | null
    output: number | null
    total: number | null
    points: (number | null)[]
  }
}
type Tokens = { access_token: string; refresh_token: string }
const expired = 'Срок входа истёк. Войдите снова.'
const unavailable = 'Сервер недоступен. Проверьте соединение и повторите попытку.'

export function validate(username: string, password: string) {
  if (!/^[\w.-]{3,64}$/.test(username))
    return 'Логин должен содержать от 3 до 64 символов. Допустимы латинские буквы, цифры, точка, дефис и подчёркивание.'
  const length = Array.from(password).length
  if (length < 8 || length > 128 || !password.trim())
    return 'Введите пароль от 8 до 128 символов.'
}

async function request(path: string, data?: object, token?: string) {
  const signal = AbortSignal.timeout(path === '/chat' ? 300_000 : 30_000)
  let response: Response
  try {
    response = await fetch('/api' + path, {
      method: data ? 'POST' : 'GET',
      headers: {
        ...(data && { 'Content-Type': 'application/json' }),
        ...(token && { Authorization: 'Bearer ' + token }),
      },
      body: JSON.stringify(data),
      cache: 'no-store',
      redirect: 'error',
      signal,
    })
  } catch {
    throw new Error(
      signal.aborted ? 'Время ожидания истекло. Обновите чат, чтобы проверить результат.' : unavailable,
    )
  }
  const body = response.status === 204 ? null : await response.json().catch(() => null)
  return { status: response.status, ok: response.ok, body }
}

function read<T>(response: Awaited<ReturnType<typeof request>>): T {
  const { ok, status, body } = response
  if (ok && body) return body
  const reason = body?.detail
  if (!ok && status < 500 && typeof reason === 'string' && /[а-яё]/i.test(reason))
    throw new Error(reason)
  throw new Error(unavailable)
}

// Credentials live only in this page, never in URLs or browser storage.
export async function signIn(
  mode: 'login' | 'register',
  username: string,
  password: string,
  expire: () => void,
) {
  let tokens = read<Tokens>(await request('/auth/' + mode, { username, password }))
  let refreshing: Promise<void> | undefined
  let closed = false

  async function refresh() {
    const response = await request('/auth/refresh', { refresh_token: tokens.refresh_token })
    if (response.status === 401 || response.status === 403) {
      closed = true
      expire()
      throw new Error(expired)
    }
    tokens = read<Tokens>(response)
  }

  async function load(text?: string): Promise<Snapshot> {
    const send = () =>
      request(text ? '/chat' : '/state', text ? { text } : undefined, tokens.access_token)
    const previous = tokens.access_token
    let response = await send()
    if (!closed && response.status === 401) {
      if (previous === tokens.access_token) {
        refreshing ??= refresh().finally(() => {
          refreshing = undefined
        })
        await refreshing
      }
      if (!closed) response = await send()
    }
    return read<Snapshot>(response)
  }

  async function logout() {
    closed = true
    await refreshing?.catch(() => {})
    const result = await request(
      '/auth/logout',
      { refresh_token: tokens.refresh_token },
      tokens.access_token,
    )
    if (!result.ok && result.status !== 401) throw new Error(unavailable)
  }
  return { username, load, logout }
}
export type Session = Awaited<ReturnType<typeof signIn>>
