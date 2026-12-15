import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Auth } from './Auth'
import { Workspace } from './Workspace'
import type { Session } from './api'
import '@fontsource-variable/manrope/index.css'
import './style.css'

function App() {
  const [session, setSession] = useState<Session>()
  const [problem, setProblem] = useState('')
  function finish(message: string) {
    setSession(undefined)
    setProblem(message)
  }
  return session ? (
    <Workspace session={session} finish={finish} />
  ) : (
    <Auth
      onStart={setSession}
      problem={problem}
      onExpire={() => finish('Сеанс истёк. Войдите снова.')}
    />
  )
}

createRoot(document.getElementById('root')!).render(<App />)
