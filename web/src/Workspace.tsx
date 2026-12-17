import { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  ChartNoAxesCombined,
  CircleHelp,
  Dumbbell,
  History,
  ListTree,
  LogOut,
  Menu,
  MessageCircle,
  RefreshCw,
  Salad,
  Scale,
  ShoppingBasket,
  UserRound,
  X,
} from 'lucide-react'
import { RetryableError, type Snapshot, type Session } from './api'
import { Brand } from './Auth'
import { Profile, Progress, RichText, Stats } from './Panels'

const chat = { id: 'chat', title: 'Чат', Icon: MessageCircle, Panel: null }
const pages = [
  chat,
  { id: 'profile', title: 'Профиль и цель', Icon: UserRound, Panel: Profile },
  { id: 'progress', title: 'Динамика веса', Icon: Scale, Panel: Progress },
  { id: 'tokens', title: 'Токены', Icon: ChartNoAxesCombined, Panel: Stats },
]
type Page = (typeof pages)[number]

const commands = [
  ['/plan ', 'Рацион', Salad],
  ['/training ', 'Тренировки', Dumbbell],
  ['/plan последняя корзина', 'Корзина', ShoppingBasket],
  ['/memory', 'Память', History],
] as const

function Question({ text }: { text: string }) {
  return (
    <div className="question">
      <b>Вы</b>
      {text}
    </div>
  )
}

function Wait() {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const start = Date.now()
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [])
  return (
    <div className="wait" role="status">
      <RefreshCw size={16} /> Ждём ответ FitAgent · {elapsed} с
    </div>
  )
}

export function Workspace({ session, finish }: { session: Session; finish: (hint: string) => void }) {
  const [data, setData] = useState<Snapshot>()
  const [draft, setDraft] = useState('')
  const [sending, setSending] = useState('')
  const [failed, setFailed] = useState<{ text: string; wait: number }>()
  const [error, setError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [page, setPage] = useState<Page>(chat)
  const [open, setOpen] = useState(false)
  const [logs, setLogs] = useState(false)
  const [leaving, setLeaving] = useState(false)
  const busy = Boolean(sending || leaving || !data)
  const { Panel } = page
  const input = useRef<HTMLTextAreaElement>(null)
  const feed = useRef<HTMLDivElement>(null)
  const version = useRef(0)
  const reading = useRef(false)
  const posting = useRef(false)
  const scrolledUp = useRef(false)
  const menuToggle = useRef<HTMLButtonElement>(null)
  const sidebar = useRef<HTMLElement>(null)

  useEffect(() => {
    if (!failed?.wait) return
    const timer = setTimeout(() => setFailed({ ...failed, wait: 0 }), failed.wait * 1000)
    return () => clearTimeout(timer)
  }, [failed])

  const waiting = (text: string) => Boolean(failed?.wait && failed.text === text.trim())
  const retry = failed?.text === draft.trim()

  async function update(silent = false, open = !silent) {
    if (sending || reading.current || leaving) return
    reading.current = true
    const id = version.current
    try {
      const current = await session.load(undefined, open)
      if (id === version.current) {
        setData(current)
        setSyncError('')
        if (!silent) setError('')
      }
    } catch (e) {
      if (id === version.current) setSyncError((e as Error).message)
    } finally {
      reading.current = false
    }
  }

  useEffect(() => {
    void update()
    return () => {
      version.current++
    }
  }, [])

  useEffect(() => {
    if (busy) return
    const sync = (event?: Event) => {
      if (!document.hidden) void update(true, !!event)
    }
    const timer = setInterval(sync, logs ? 2000 : 30000)
    document.addEventListener('visibilitychange', sync)
    return () => {
      clearInterval(timer)
      document.removeEventListener('visibilitychange', sync)
    }
  }, [logs, busy])

  useEffect(() => {
    if (!window.matchMedia) return
    const mobile = window.matchMedia('(max-width: 850px)')
    const close = () => setOpen(false)
    mobile.addEventListener('change', close)
    return () => mobile.removeEventListener('change', close)
  }, [])

  useEffect(() => {
    if (open) sidebar.current?.querySelector('button')?.focus()
    const keys = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (open) {
          setOpen(false)
          requestAnimationFrame(() => menuToggle.current?.focus())
        } else {
          navigate(chat)
        }
      }
    }
    window.addEventListener('keydown', keys)
    return () => window.removeEventListener('keydown', keys)
  }, [open])

  useEffect(() => {
    if (feed.current && !scrolledUp.current) feed.current.scrollTop = feed.current.scrollHeight
  }, [data, sending, page, logs])

  async function logout() {
    version.current++
    setLeaving(true)
    try {
      await session.logout()
      finish('')
    } catch {
      finish('Вы вышли на этом устройстве. Сервер не подтвердил завершение сеанса.')
    }
  }

  function navigate(target: Page) {
    setPage(target)
    setOpen(false)
    scrolledUp.current = false
  }

  async function send(raw: string) {
    const text = raw.trim()
    if (!text || busy || posting.current || waiting(text)) return
    if (Array.from(text).length > 8000 || text.includes('\u0000')) {
      setError('Введите сообщение длиной от 1 до 8 000 символов без нулевых символов.')
      return
    }
    setDraft('')
    setError('')
    if (text === '/exit') return logout()
    if (text === '/logs') return setLogs((v) => !v)
    const target = pages.find(({ id }) => text === '/' + id)
    if (target) return navigate(target)
    version.current++
    scrolledUp.current = false
    posting.current = true
    setFailed(undefined)
    setSending(text)
    try {
      setData(await session.load(text))
      setSyncError('')
    } catch (e) {
      setError((e as Error).message)
      if (e instanceof RetryableError) setFailed({ text, wait: e.retryAfter })
      setDraft(raw)
    } finally {
      posting.current = false
      setSending('')
      input.current?.focus()
    }
  }

  function prepare(command: string) {
    navigate(chat)
    setDraft(command)
    requestAnimationFrame(() => {
      input.current?.focus()
      input.current?.setSelectionRange(command.length, command.length)
    })
  }

  return (
    <main className="workspace">
      {open && <button className="shade" aria-label="Закрыть меню" onClick={() => setOpen(false)} />}
      <aside ref={sidebar} className={open ? 'open' : ''}>
        <Brand />
        <nav aria-label="Разделы">
          {pages.map((item) => (
            <button
              key={item.id}
              onClick={() => navigate(item)}
              aria-current={page === item ? 'page' : undefined}
            >
              <item.Icon />
              {item.title}
            </button>
          ))}
        </nav>
        <nav aria-label="Команды">
          <small>В чате</small>
          {commands.map(([cmd, title, Icon]) => (
            <button key={cmd} disabled={busy} onClick={() => prepare(cmd)}>
              <Icon />
              {title}
            </button>
          ))}
        </nav>
        <button onClick={() => prepare('/help')} disabled={busy}>
          <CircleHelp />
          Справка
        </button>
        <div className="account">
          <span>{session.username}</span>
          <button aria-label="Выйти" title="Выйти" onClick={logout} disabled={leaving}>
            <LogOut />
          </button>
        </div>
      </aside>
      <section className="work" inert={open}>
        <header>
          <button ref={menuToggle} className="mobile" aria-label="Меню" onClick={() => setOpen(true)}>
            <Menu />
          </button>
          <h1>{page === chat ? 'Чат с FitAgent' : page.title}</h1>
          <button aria-label="Обновить" title="Обновить" disabled={!!sending} onClick={() => update()}>
            <RefreshCw />
          </button>
          {page === chat ? (
            <button aria-pressed={logs} onClick={() => setLogs(!logs)}>
              <ListTree />
              Журнал
            </button>
          ) : (
            <button onClick={() => navigate(chat)}>
              В чат
              <X />
            </button>
          )}
        </header>
        {(error || syncError) && <div role="alert">{error || syncError}</div>}
        {!data && !syncError && <p className="center">Загружаем ваш профиль…</p>}
        {data && Panel && (
          <article className="sheet">
            <Panel data={data} />
          </article>
        )}
        {data && page === chat && (
          <>
            <div
              className="feed"
              role="log"
              ref={feed}
              onScroll={(e) => {
                const el = e.currentTarget
                scrolledUp.current = el.scrollHeight - el.scrollTop - el.clientHeight > 90
              }}
            >
              <div className="column">
                {data.messages.map(({ role, content }, i) =>
                  role === 'user' ? (
                    <Question key={i} text={content} />
                  ) : (
                    <article key={i} className="answer">
                      <b>
                        <img src="/mark.svg" width="26" height="26" alt="" />
                        FitAgent
                      </b>
                      <RichText value={content} />
                    </article>
                  ),
                )}
                {sending && (
                  <>
                    <Question text={sending} />
                    <Wait />
                  </>
                )}
              </div>
            </div>
            <div className="column compose">
              {!busy && (
                <div className="choices">
                  {data.choices.map((choice, i) => (
                    <button key={i} disabled={waiting(choice)} onClick={() => send(choice)}>
                      {choice}
                    </button>
                  ))}
                </div>
              )}
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  void send(draft)
                }}
              >
                <textarea
                  aria-label="Сообщение"
                  ref={input}
                  placeholder="Ответьте или введите /help"
                  value={draft}
                  readOnly={busy}
                  rows={2}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault()
                      void send(draft)
                    }
                  }}
                />
                <button
                  className="primary"
                  aria-label={retry ? 'Повторить отправку' : 'Отправить'}
                  disabled={busy || !draft.trim() || waiting(draft)}
                >
                  {retry ? <RefreshCw /> : <ArrowUp />}
                </button>
              </form>
              <small>
                {waiting(draft)
                  ? 'Повтор станет доступен после паузы. Сообщение не отправится автоматически.'
                  : 'FitAgent может ошибаться. Проверяйте важные рекомендации.'}
              </small>
            </div>
            {logs && (
              <section className="logs" aria-label="Журнал событий">
                <Stats data={data} chart={false} />
              </section>
            )}
          </>
        )}
      </section>
    </main>
  )
}
