import { memo } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Snapshot } from './api'

export const RichText = memo(({ value }: { value: string }) => (
  <div className="rich">
    <Markdown
      remarkPlugins={[remarkGfm]}
      skipHtml
      components={{
        img: ({ alt }) => <>{alt}</>,
        a: ({ href, children }) =>
          href?.startsWith('https://') ? (
            <a href={href} target="_blank" rel="noopener noreferrer">
              {children}
            </a>
          ) : (
            <>{children}</>
          ),
      }}
    >
      {value}
    </Markdown>
  </div>
))

function Chart({ values, unit }: { values: (number | null)[]; unit: string }) {
  const known = values.filter((v) => v !== null)
  if (!known.length) return <p>Пока нет данных для графика.</p>
  const min = known.reduce((a, b) => Math.min(a, b))
  const max = known.reduce((a, b) => Math.max(a, b))
  const size = Math.ceil(values.length / 80)
  const count = Math.ceil(values.length / size)
  const dots = Array.from({ length: count }, (_, i) => {
    const group = values.slice(i * size, (i + 1) * size)
    const value = group.reverse().find((n) => n !== null)
    return {
      x: count > 1 ? 15 + (i * 530) / (count - 1) : 280,
      y: value == null || max === min ? 95 : 160 - ((value - min) / (max - min)) * 130,
      value,
      missing: group.includes(null),
    }
  })
  return (
    <figure>
      <figcaption>
        {min} – {max} {unit}
      </figcaption>
      <svg
        viewBox="0 0 560 190"
        role="img"
        aria-label={'Динамика от ' + known[0] + ' до ' + known.at(-1)}
      >
        {[30, 95, 160].map((y) => (
          <path key={y} d={'M0 ' + y + 'h560'} stroke="#d7ddcb" />
        ))}
        {dots.map(({ x, y, value, missing }, i) => (
          <g key={i}>
            {i > 0 && value != null && dots[i - 1].value != null && (
              <line
                x1={dots[i - 1].x}
                y1={dots[i - 1].y}
                x2={x}
                y2={y}
                stroke="#20754c"
                strokeWidth="3"
              />
            )}
            {value != null && (
              <circle cx={x} cy={y} r={4} fill="#155c3d">
                <title>
                  {value} {unit}
                </title>
              </circle>
            )}
            {missing && (
              <text x={x} y={y - 10} textAnchor="middle">
                ?
              </text>
            )}
          </g>
        ))}
      </svg>
      <small>
        № 1 — № {values.length}
        {known.length !== values.length && ' · ? — неполные данные'}
      </small>
    </figure>
  )
}

export function Profile({ data }: { data: Snapshot }) {
  return (
    <>
      <h2>Профиль и цель</h2>
      <p>Об изменениях сообщайте в чате.</p>
      <RichText value={data.profile || 'Чтобы заполнить профиль, ответьте на вопросы FitAgent.'} />
    </>
  )
}

export function Progress({ data }: { data: Snapshot }) {
  const measurements = [...data.progress].sort((a, b) => a.date.localeCompare(b.date)).slice(-30)
  return (
    <>
      <h2>Динамика веса</h2>
      <p>Последние 30 измерений</p>
      <Chart values={measurements.map((item) => item.weight)} unit="кг" />
      {measurements.reverse().map(({ date, weight }, i) => (
        <div className="row" key={i}>
          <time dateTime={date}>{date.split('-').reverse().join('.')}</time>
          <b>{weight} кг</b>
        </div>
      ))}
    </>
  )
}

export function Stats({ data, chart = true }: { data: Snapshot; chart?: boolean }) {
  const { tokens } = data
  return (
    <>
      {chart && <h2>Расход токенов</h2>}
      <div className="numbers">
        <span>
          Вход<b>{tokens.input ?? '—'}</b>
        </span>
        <span>
          Выход<b>{tokens.output ?? '—'}</b>
        </span>
        <span>
          Всего<b>{tokens.total ?? '—'}</b>
        </span>
      </div>
      {chart ? (
        <>
          <p>Накопленный расход по обращениям к модели</p>
          <Chart values={tokens.points} unit="токенов" />
        </>
      ) : (
        <div className="events">
          {data.logs.length
            ? data.logs.map((line, i) => <div key={i}>{line}</div>)
            : 'Событий пока нет.'}
        </div>
      )}
    </>
  )
}
