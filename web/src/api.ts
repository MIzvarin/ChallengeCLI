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

export class RetryableError extends Error {
  constructor(message: string, readonly retryAfter: number) {
    super(message)
  }
}

export function validate(username: string, password: string) {
  if (!/^[\w.-]{3,64}$/.test(username))
    return 'Логин должен содержать от 3 до 64 символов. Допустимы латинские буквы, цифры, точка, дефис и подчёркивание.'
  const length = Array.from(password).length
  if (length < 8 || length > 128 || !password.trim())
    return 'Введите пароль от 8 до 128 символов.'
}

async function request(path: string, data?: object, token?: string, open = false) {
  const signal = AbortSignal.timeout(path === '/chat' ? 360_000 : path === '/state' ? 90_000 : 30_000)
  let response: Response
  try {
    response = await fetch('/api' + path, {
      method: data ? 'POST' : 'GET',
      headers: {
        ...(open && { 'X-Chat-Open': '1' }),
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
      path === '/chat'
        ? 'Нет ответа от FitAgent. Перед повторной отправкой обновите чат и проверьте результат.'
        : unavailable,
    )
  }
  const body = response.status === 204 ? null : await response.json().catch(() => null)
  const retryAfter = Number(response.headers.get('Retry-After'))
  const final = response.headers.get('X-Chat-Final') === '1'
  return { status: response.status, ok: response.ok, body, retryAfter, final }
}

function read<T>(response: Awaited<ReturnType<typeof request>>): T {
  const { ok, status, body, retryAfter } = response
  if (ok && body) return body
  const reason = body?.detail
  if (status === 429 || status === 503 || status === 504) {
    const safe = typeof reason === 'string' && /^[А-Яа-яЁё][А-Яа-яЁё0-9 .,:!–—-]{0,499}$/.test(reason)
    const fallback = {
      429: 'Слишком много запросов. Повторите попытку позже.',
      503: 'Сервис временно недоступен. Повторите попытку позже.',
      504: 'Время обработки истекло. Обновите чат и проверьте результат перед повторной отправкой.',
    }[status]
    const wait =
      Number.isInteger(retryAfter) && retryAfter > 0 && retryAfter <= 86400 ? retryAfter : 0
    throw new RetryableError(safe ? reason : fallback, wait)
  }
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
  let pending: { text: string; localId: string } | undefined

  async function refresh() {
    const response = await request('/auth/refresh', { refresh_token: tokens.refresh_token })
    if (response.status === 401 || response.status === 403) {
      closed = true
      expire()
      throw new Error(expired)
    }
    tokens = read<Tokens>(response)
  }

  async function load(text?: string, open = true): Promise<Snapshot> {
    if (text && pending?.text !== text) pending = { text, localId: crypto.randomUUID() }
    const message = text ? pending : undefined
    const send = () =>
      request(message ? '/chat' : '/state', message, tokens.access_token, !message && open)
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
    const clear = () => {
      if (message && pending === message) pending = undefined
    }
    if (response.final) clear()
    const result = read<Snapshot>(response)
    clear()
    return result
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
