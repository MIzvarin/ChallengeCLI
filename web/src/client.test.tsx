// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { signIn, validate, type Snapshot } from './api'
import { Auth } from './Auth'
import { RichText, Stats } from './Panels'
import { Workspace } from './Workspace'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const first: Snapshot = {
  messages: [{ role: 'assistant', content: 'Выберите вариант' }],
  logs: ['Запрос завершён'],
  progress: [{ date: '2026-02-01', weight: 67.5 }],
  profile: 'Рост 175 см',
  choices: ['Принять'],
  tokens: { input: 12, output: 13, total: 25, points: [5, null, 25] },
}

it('показывает требования к логину и паролю до отправки', () => {
  expect(validate('а.б', '12345678')).toMatch(/Логин/)
  expect(validate('abc', '        ')).toMatch(/пароль/)
  expect(validate('x'.repeat(65), '12345678')).toMatch(/Логин/)
  expect(validate('a-b.c_9', 'надёжный пароль')).toBeUndefined()
  expect(validate('alex', '😀'.repeat(7))).toMatch(/пароль/)
  expect(validate('alex', '😀'.repeat(128))).toBeUndefined()
  expect(validate('alex', '😀'.repeat(129))).toMatch(/пароль/)
})

it('регистрация валидирует данные и показывает ошибки на русском', async () => {
  const request = vi
    .fn()
    .mockResolvedValue(Response.json({ detail: 'Логин уже занят.' }, { status: 409 }))
  vi.stubGlobal('fetch', request)
  render(<Auth onStart={vi.fn()} onExpire={vi.fn()} problem="" />)
  fireEvent.click(screen.getByText('Создать аккаунт'))
  screen.getByText(/GPT 6 Luna.*до 30 дней/)
  fireEvent.click(screen.getByText('Зарегистрироваться'))
  expect(request).not.toHaveBeenCalled()
  expect(screen.getByRole('alert').textContent).toMatch(/Логин/)
  fireEvent.change(screen.getByLabelText('Логин'), { target: { value: 'alex' } })
  fireEvent.change(screen.getByLabelText('Пароль'), { target: { value: '123456789' } })
  fireEvent.click(screen.getByText('Зарегистрироваться'))
  await screen.findByText('Логин уже занят.')
  expect(request.mock.calls[0][0]).toBe('/api/auth/register')
})

it('продлевает сеанс и отзывает новый refresh-токен при выходе', async () => {
  const setItem = vi.fn()
  vi.stubGlobal('localStorage', { setItem })
  vi.stubGlobal('sessionStorage', { setItem })
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'access', refresh_token: 'first' }))
    .mockResolvedValueOnce(Response.json({}, { status: 401 }))
    .mockResolvedValueOnce(Response.json({ access_token: 'renewed', refresh_token: 'next' }))
    .mockResolvedValueOnce(Response.json(first))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  expect(await session.load('Тест')).toEqual(first)
  await session.logout()
  expect(request.mock.calls.map(([url]) => url)).toEqual([
    '/api/auth/login',
    '/api/chat',
    '/api/auth/refresh',
    '/api/chat',
    '/api/auth/logout',
  ])
  expect(request.mock.calls[1][1].body).toBe(request.mock.calls[3][1].body)
  expect(request.mock.calls[3][1].headers.Authorization).toBe('Bearer renewed')
  expect(JSON.parse(request.mock.calls[4][1].body)).toEqual({ refresh_token: 'next' })
  expect(setItem).not.toHaveBeenCalled()
})

it('отправляет подтверждение изменения роста только отдельной командой', async () => {
  const proposal = 'Подтвердите изменение роста командой /confirm 42'
  const saved = 'Рост изменён.'
  const reply = (content: string) =>
    Response.json({ ...first, messages: [{ role: 'assistant', content }], choices: [] })
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'one', refresh_token: 'first' }))
    .mockResolvedValueOnce(reply(proposal))
    .mockResolvedValueOnce(reply(saved))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  expect((await session.load('Измени рост на 180 см')).messages[0].content).toBe(proposal)
  expect(request).toHaveBeenCalledTimes(2)
  expect(JSON.parse(request.mock.calls[1][1].body)).toMatchObject({ text: 'Измени рост на 180 см' })
  expect((await session.load('/confirm 42')).messages[0].content).toBe(saved)
  expect(request).toHaveBeenCalledTimes(3)
  for (const [url, options] of request.mock.calls.slice(1)) {
    expect(url).toBe('/api/chat')
    expect(options.method).toBe('POST')
    expect(options.headers.Authorization).toBe('Bearer one')
  }
  expect(JSON.parse(request.mock.calls[2][1].body)).toMatchObject({ text: '/confirm 42' })
})

it('сохраняет localId при обрыве и обновлении чата до получения результата', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockRejectedValueOnce(new Error('network'))
    .mockResolvedValueOnce(Response.json(first))
    .mockResolvedValueOnce(Response.json(first))
    .mockResolvedValueOnce(Response.json({}, { status: 409 }))
    .mockImplementation(() => Promise.resolve(Response.json(first)))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  await expect(session.load('Тест')).rejects.toThrow(/Нет ответа/)
  const body = request.mock.calls[1][1].body
  expect(JSON.parse(body).localId).toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/)
  expect(request.mock.calls[1][1].headers['X-Chat-Open']).toBeUndefined()
  await session.load()
  expect(request.mock.calls[2][1].headers['X-Chat-Open']).toBe('1')
  await session.load(undefined, false)
  expect(request.mock.calls[3][1].headers['X-Chat-Open']).toBeUndefined()
  await expect(session.load('Тест')).rejects.toThrow()
  expect(request.mock.calls[4][1].body).toBe(body)
  await session.load('Тест')
  expect(request.mock.calls[5][1].body).toBe(body)
  await session.load('Тест')
  expect(request.mock.calls[6][1].body).not.toBe(body)
})

it('создаёт новый localId после окончательного отказа сервера', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockResolvedValueOnce(Response.json({ detail: 'Проверьте чат.' }, {
      status: 409, headers: { 'X-Chat-Final': '1' },
    }))
    .mockResolvedValueOnce(Response.json(first))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  await expect(session.load('Тест')).rejects.toThrow(/Проверьте чат/)
  await session.load('Тест')
  expect(request.mock.calls[1][1].body).not.toBe(request.mock.calls[2][1].body)
})

it('скрывает техническую ошибку и не повторяет сбой автоматически', async () => {
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockResolvedValueOnce(Response.json({ detail: 'Traceback' }, { status: 500 }))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  await expect(session.load('Тест')).rejects.toThrow(/Сервер недоступен/)
  expect(request).toHaveBeenCalledTimes(2)
})

it.each([
  [429, 'Достигнут лимит запросов. Повторите через минуту.'],
  [429, 'Дневной бюджет исчерпан. Доступ восстановится в 00:00 МСК.'],
  [503, 'Очередь заполнена. Повторите через минуту.'],
  [504, 'Время обработки истекло. Обновите чат и проверьте результат перед повторной отправкой.'],
] as const)('показывает %i, сохраняет сообщение и ждёт ручной повтор (%s)', async (status, detail) => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockResolvedValueOnce(Response.json(first))
    .mockResolvedValueOnce(Response.json({ detail }, { status, headers: { 'Retry-After': '60' } }))
    .mockImplementation(() => Promise.resolve(Response.json(first)))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  render(<Workspace session={session} finish={vi.fn()} />)
  const choice = await screen.findByText('Принять')
  vi.useFakeTimers()
  await act(async () => { fireEvent.click(choice) })
  expect(screen.getByRole('alert').textContent).toBe(detail)
  const input = screen.getByLabelText('Сообщение') as HTMLTextAreaElement
  expect(input.value).toBe('Принять')
  const retry = screen.getByLabelText('Повторить отправку') as HTMLButtonElement
  expect(retry.disabled).toBe(true)
  fireEvent.keyDown(input, { key: 'Enter' })
  expect(request).toHaveBeenCalledTimes(3)
  await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
  expect(retry.disabled).toBe(false)
  expect(request.mock.calls.filter(([url]) => url === '/api/chat')).toHaveLength(1)
  await act(async () => { fireEvent.click(retry) })
  const messages = request.mock.calls.filter(([url]) => url === '/api/chat')
  expect(messages).toHaveLength(2)
  const original = JSON.parse(messages[0][1].body)
  expect(original.localId).toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/)
  expect(JSON.parse(messages[1][1].body)).toEqual({ text: 'Принять', localId: original.localId })
  expect(screen.queryByRole('alert')).toBeNull()
  expect(input.value).toBe('')
})

it('скрывает HTML шлюза при 504 и сохраняет localId при ручном обновлении', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockResolvedValueOnce(Response.json(first))
    .mockResolvedValueOnce(new Response('<h1>Gateway Timeout</h1>', { status: 504 }))
    .mockImplementation(() => Promise.resolve(Response.json(first)))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  render(<Workspace session={session} finish={vi.fn()} />)
  fireEvent.click(await screen.findByText('Принять'))
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Время обработки истекло. Обновите чат и проверьте результат перед повторной отправкой.',
  )
  fireEvent.click(screen.getByLabelText('Обновить'))
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  expect(request.mock.calls[3][0]).toBe('/api/state')
  await act(async () => { fireEvent.click(screen.getByLabelText('Повторить отправку')) })
  expect(request.mock.calls[4][0]).toBe('/api/chat')
  expect(request.mock.calls[4][1].body).toBe(request.mock.calls[2][1].body)
})

it('защищает от двойной отправки и скрывает технический текст при перегрузке', async () => {
  let release!: (response: Response) => void
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'a', refresh_token: 'b' }))
    .mockResolvedValueOnce(Response.json(first))
    .mockReturnValueOnce(new Promise<Response>((resolve) => { release = resolve }))
  vi.stubGlobal('fetch', request)
  const session = await signIn('login', 'alex', 'passphrase', vi.fn())
  render(<Workspace session={session} finish={vi.fn()} />)
  const input = await screen.findByLabelText('Сообщение')
  fireEvent.change(input, { target: { value: 'Мои цели' } })
  fireEvent.keyDown(input, { key: 'Enter' })
  fireEvent.keyDown(input, { key: 'Enter' })
  screen.getByText(/Ждём ответ FitAgent/)
  expect(request).toHaveBeenCalledTimes(3)
  release(Response.json({ detail: 'Ошибка Traceback secret' }, { status: 503 }))
  expect((await screen.findByRole('alert')).textContent).toBe('Сервис временно недоступен. Повторите попытку позже.')
})

it('показывает текст и ссылки без HTML и внешних изображений', () => {
  const { container } = render(
    <RichText
      value={
        '**Меню** [Корзина](https://example.test) ![](https://example.test) <script>alert(1)</script> [X](javascript:alert(1))'
      }
    />,
  )
  expect(container.querySelector('img,script')).toBeNull()
  expect(container.querySelector('strong')?.textContent).toBe('Меню')
  expect(screen.getAllByRole('link')).toHaveLength(1)
})

it('поддерживает опрос, профиль, вес, журнал, команды и завершение сеанса', async () => {
  const load = vi
    .fn()
    .mockResolvedValueOnce(first)
    .mockResolvedValue({
      ...first,
      messages: [{ role: 'assistant', content: 'Ответ принят' }],
      choices: [],
    })
  const finish = vi.fn()
  render(<Workspace session={{ load, username: 'alex', logout: vi.fn() }} finish={finish} />)
  fireEvent.click(await screen.findByText('Принять'))
  await screen.findByText('Ответ принят')
  expect(load).toHaveBeenCalledWith('Принять')
  fireEvent.click(screen.getByText('Профиль и цель'))
  screen.getByText('Рост 175 см')
  fireEvent.click(screen.getByText('Динамика веса'))
  screen.getByText('67.5 кг', { selector: 'b' })
  fireEvent.click(screen.getByText('Токены'))
  screen.getByText(/неполные данные/)
  fireEvent.click(screen.getByText('Память'))
  const input = screen.getByLabelText('Сообщение')
  expect((input as HTMLTextAreaElement).value).toBe('/memory')
  fireEvent.keyDown(input, { key: 'Enter' })
  expect(load).toHaveBeenCalledWith('/memory')
  fireEvent.click(screen.getByText('Журнал'))
  screen.getByText('Запрос завершён')
  fireEvent.click(screen.getByLabelText('Выйти'))
  await waitFor(() => expect(finish).toHaveBeenCalledWith(''))
})

it('не подменяет отсутствие статистики нулём', () => {
  render(<Stats data={{ ...first, tokens: { ...first.tokens, points: [null] } }} chart />)
  screen.getByText('Пока нет данных для графика.')
})

it('истечение refresh-токена завершает сеанс', async () => {
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ access_token: 'access', refresh_token: 'first' }))
    .mockResolvedValueOnce(Response.json({}, { status: 401 }))
    .mockResolvedValueOnce(Response.json({}, { status: 401 }))
  vi.stubGlobal('fetch', request)
  const expire = vi.fn()
  const session = await signIn('login', 'alex', 'passphrase', expire)
  await expect(session.load()).rejects.toThrow(/Войдите снова/)
  expect(expire).toHaveBeenCalledOnce()
  expect(request).toHaveBeenCalledTimes(3)
})

it('не отправляет пустой текст, возвращает черновик при ошибке', async () => {
  const load = vi.fn().mockResolvedValueOnce(first).mockRejectedValue(new Error('Ошибка отправки.'))
  render(<Workspace session={{ load, username: 'alex', logout: vi.fn() }} finish={vi.fn()} />)
  const input = await screen.findByLabelText('Сообщение')
  fireEvent.change(input, { target: { value: '   ' } })
  fireEvent.keyDown(input, { key: 'Enter' })
  expect(load).toHaveBeenCalledTimes(1)
  fireEvent.change(input, { target: { value: 'Мой вес 70 кг' } })
  fireEvent.keyDown(input, { key: 'Enter' })
  await screen.findByText('Ошибка отправки.')
  expect((input as HTMLTextAreaElement).value).toBe('Мой вес 70 кг')
  expect(load).toHaveBeenCalledTimes(2)
})

it('команды разделов переключают экран локально, Escape возвращает в чат', async () => {
  const load = vi.fn().mockResolvedValue(first)
  render(<Workspace session={{ load, username: 'alex', logout: vi.fn() }} finish={vi.fn()} />)
  const input = await screen.findByLabelText('Сообщение')
  fireEvent.change(input, { target: { value: '/tokens' } })
  fireEvent.keyDown(input, { key: 'Enter' })
  screen.getByRole('heading', { name: 'Расход токенов' })
  expect(screen.getByRole('button', { name: 'Токены' }).getAttribute('aria-current')).toBe('page')
  fireEvent.keyDown(window, { key: 'Escape' })
  screen.getByRole('heading', { name: 'Чат с FitAgent' })
  expect(load).toHaveBeenCalledOnce()
})
