import { useState, type FormEvent } from 'react'
import { ArrowUpRight, Eye, EyeOff, KeyRound, UserRound } from 'lucide-react'
import { type Session, signIn, validate } from './api'

export function Brand() {
  return (
    <div className="brand">
      <img src="/mark.svg" width="38" height="38" alt="" />
      FitAgent
    </div>
  )
}

export function Auth({
  onStart,
  onExpire,
  problem,
}: {
  onStart: (session: Session) => void
  onExpire: () => void
  problem: string
}) {
  const [signup, setSignup] = useState(false)
  const [visible, setVisible] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState(problem)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending) return
    const values = new FormData(event.currentTarget)
    const username = String(values.get('username')).trim()
    const password = String(values.get('password'))
    const failure = validate(username, password)
    if (failure) return setError(failure)
    setError('')
    setPending(true)
    try {
      onStart(await signIn(signup ? 'register' : 'login', username, password, onExpire))
    } catch (e) {
      setError((e as Error).message)
      setPending(false)
    }
  }

  return (
    <main className="welcome">
      <section className="vista">
        <Brand />
        <h1>
          Питание и тренировки
          <br />
          <em>в вашем ритме.</em>
        </h1>
      </section>
      <div className="auth">
        <form onSubmit={submit} noValidate>
          <h2>{signup ? 'Создать аккаунт' : 'С возвращением!'}</h2>
          <p>
            {signup
              ? 'Ответьте на вопросы в чате, чтобы настроить личный план.'
              : 'Войдите, чтобы продолжить работу с FitAgent.'}
          </p>
          <label htmlFor="username">Логин</label>
          <div className="field">
            <UserRound />
            <input
              id="username"
              name="username"
              autoComplete="username"
              autoCapitalize="none"
              spellCheck={false}
              placeholder={signup ? 'От 3 символов латиницей' : 'Ваш логин'}
              required
            />
          </div>
          <label htmlFor="password">Пароль</label>
          <div className="field">
            <KeyRound />
            <input
              id="password"
              name="password"
              type={visible ? 'text' : 'password'}
              autoComplete={signup ? 'new-password' : 'current-password'}
              placeholder={signup ? 'От 8 символов' : 'Ваш пароль'}
              required
            />
            <button
              type="button"
              aria-label={visible ? 'Скрыть пароль' : 'Показать пароль'}
              onClick={() => setVisible(!visible)}
            >
              {visible ? <EyeOff /> : <Eye />}
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          {signup && (
            <small>
              Для взрослых 18+. Для подготовки ответов данные чата и профиля передаются через
              OpenCode Go в DeepSeek. Для выбора действий и справки используется GPT 6 Luna.
              Поставщик Luna может хранить данные запроса до 30 дней.
            </small>
          )}
          <button className="primary" disabled={pending}>
            {pending ? 'Подождите…' : signup ? 'Зарегистрироваться' : 'Войти'} <ArrowUpRight />
          </button>
          <div className="switch">
            {signup ? 'Есть аккаунт?' : 'Впервые здесь?'}
            <button
              type="button"
              disabled={pending}
              onClick={() => {
                setSignup(!signup)
                setVisible(false)
                setError('')
              }}
            >
              {signup ? 'Войти' : 'Создать аккаунт'}
            </button>
          </div>
        </form>
      </div>
    </main>
  )
}
