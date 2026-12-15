package fitagent

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.*
import io.ktor.http.*
import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import kotlin.test.*

class FitApiTest {
    private fun TestScope.testEngine(handler: MockRequestHandler) = MockEngine(
        MockEngineConfig().apply {
            dispatcher = StandardTestDispatcher(testScheduler)
            addHandler(handler)
        }
    )

    private val tokens = object : TokenStore {
        var current: String? = null
        override fun read() = current
        override fun save(token: String?) { current = token }
    }

    private val login = """{"access_token":"one","refresh_token":"first"}"""
    private val state = """
        {"messages":[{"role":"assistant","content":"Ваш рост?"}],"profile":"Профиль",
         "progress":[{"date":"2026-12-15","weight":79.8}],"logs":["Готово"],
         "tokens":{"input":2,"output":4,"total":6,"points":[6,null]},"choices":["нет"]}
    """.trimIndent()

    @Test
    fun rejectsInvalidInputBeforeSending() = runTest {
        val api = FitApi(HttpClient(testEngine { error("Запрос не ожидался") }), tokens)
        assertContains(assertFailsWith<ApiError> { api.authenticate("аб", "password", true) }.explanation, "Логин")
        assertContains(assertFailsWith<ApiError> { api.authenticate("user", " ", false) }.explanation, "пароль")
        assertContains(assertFailsWith<ApiError> { api.state(" ") }.explanation, "сообщение")
        assertContains(assertFailsWith<ApiError> { api.state("а".repeat(8001)) }.explanation, "8000")
    }

    @Test
    fun unicodeLimitsCountCodePoints() = runTest {
        val emoji = "😀"
        assertNotNull(credentialsError("user", emoji.repeat(7)))
        assertNull(credentialsError("user", emoji.repeat(8)))
        assertNull(credentialsError("user", emoji.repeat(128)))
        assertNotNull(credentialsError("user", emoji.repeat(129)))
        val engine = testEngine {
            when (it.url.encodedPath) {
                "/api/auth/login" -> respondOk(login)
                "/api/chat" -> respondOk(state)
                else -> error("Запрос не ожидался")
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", emoji.repeat(65), false)
        val message = emoji.repeat(7999) + "я"
        api.state(message)
        assertContains(assertFailsWith<ApiError> { api.state(message + "а") }.explanation, "8000")
        assertEquals(2, engine.requestHistory.size)
    }

    @Test
    fun logoutClearsCredentialsAfterSlowPollEvenWhenServerTimesOut() = runTest {
        val started = CompletableDeferred<Unit>()
        val finish = CompletableDeferred<Unit>()
        val engine = testEngine {
            when (it.url.encodedPath) {
                "/api/auth/login" -> respondOk(login)
                "/api/state" -> {
                    started.complete(Unit)
                    finish.await()
                    respondOk(state)
                }
                "/api/auth/logout" -> awaitCancellation()
                else -> error("Запрос не ожидался")
            }
        }
        val client = HttpClient(engine)
        val api = FitApi(client, tokens)
        api.authenticate("user", "some-password", false)
        val poll = launch { api.state() }
        started.await()
        val logout = async { assertFailsWith<ApiError> { api.logout() } }
        delay(13_000)
        finish.complete(Unit)
        poll.join()
        assertContains(logout.await().explanation, "выход выполнен")
        assertFalse(api.signedIn)
        assertFalse(FitApi(client, tokens).signedIn)
        client.close()
    }

    @Test
    fun sendsConfirmationOnlyAfterExplicitCommand() = runTest {
        val proposal = "Подтвердите изменение роста командой /confirm 42"
        val saved = "Рост изменён."
        val replies = listOf(proposal, saved).iterator()
        val engine = testEngine { request ->
            when (request.url.encodedPath) {
                "/api/auth/login" -> respondOk(login)
                "/api/chat" -> {
                    assertEquals(HttpMethod.Post, request.method)
                    assertEquals("Bearer one", request.headers[HttpHeaders.Authorization])
                    respondOk(state.replace("Ваш рост?", replies.next()))
                }
                else -> error("Неожиданный запрос")
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", false)
        assertEquals(proposal, api.state("Измени рост на 180 см").messages.single().content)
        assertEquals(2, engine.requestHistory.size)
        assertEquals(
            """{"text":"Измени рост на 180 см"}""",
            engine.requestHistory.last().body.toByteArray().decodeToString()
        )
        assertEquals(saved, api.state("/confirm 42").messages.single().content)
        assertEquals(3, engine.requestHistory.size)
        assertEquals(
            """{"text":"/confirm 42"}""",
            engine.requestHistory.last().body.toByteArray().decodeToString()
        )
    }

    @Test
    fun registerRefreshChatAndLogout() = runTest {
        val engine = testEngine { request ->
            assertEquals("https", request.url.protocol.name)
            when (request.url.encodedPath) {
                "/api/auth/register" -> respondOk(login)
                "/api/chat" -> {
                    assertContains(request.body.toByteArray().decodeToString(), "180")
                    when (request.headers[HttpHeaders.Authorization]) {
                        "Bearer one" -> respondError(HttpStatusCode.Unauthorized)
                        "Bearer two" -> respondOk(state)
                        else -> error("Нет доступа")
                    }
                }
                "/api/auth/refresh" -> {
                    assertContains(request.body.toByteArray().decodeToString(), "first")
                    respondOk("""{"access_token":"two","refresh_token":"second"}""")
                }
                "/api/auth/logout" -> {
                    assertContains(request.body.toByteArray().decodeToString(), "second")
                    respond("", HttpStatusCode.NoContent)
                }
                else -> error("Неизвестный путь")
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", true)
        assertEquals("first", tokens.read())
        val result = api.state("180")
        assertEquals("Ваш рост?", result.messages.single().content)
        assertEquals(79.8, result.progress.single().weight)
        assertEquals(listOf<Long?>(6, null), result.tokens.points)
        assertEquals("second", tokens.read())
        api.logout()
        assertFalse(api.signedIn)
        assertNull(tokens.read())
        assertEquals(5, engine.requestHistory.size)
    }

    @Test
    fun rejectsExpiredRefreshOnStartup() = runTest {
        tokens.save("invalid")
        val api = FitApi(HttpClient(testEngine { respondError(HttpStatusCode.Unauthorized) }), tokens)
        assertContains(assertFailsWith<ApiError> { api.state() }.explanation, "Войдите снова")
        assertFalse(api.signedIn)
    }

    @Test
    fun noRetryOrTechnicalDetailsOnServerError() = runTest {
        tokens.save("valid")
        val engine = testEngine {
            if (it.url.encodedPath == "/api/auth/refresh") respondOk(login)
            else respondError(HttpStatusCode.InternalServerError, "Traceback secret")
        }
        val api = FitApi(HttpClient(engine), tokens)
        assertFalse(assertFailsWith<ApiError> { api.state("тест") }.explanation.contains("secret"))
        assertTrue(api.signedIn)
        assertEquals(2, engine.requestHistory.size)
    }

    @Test
    fun supportsUnknownUsageAndCompleteProfile() = runTest {
        val engine = testEngine { request ->
            when (request.url.encodedPath) {
                "/api/auth/login" -> respondOk(login)
                "/api/state" -> {
                    assertEquals("Bearer one", request.headers[HttpHeaders.Authorization])
                    respondOk(
                        """{"messages":[],"profile":"Анна","profile_ready":true,"logs":[],"progress":[],
                            "tokens":{"input":null,"output":null,"total":null,"points":[null]},"choices":["нет"]}"""
                    )
                }
                else -> error("Неизвестный путь")
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", false)
        val snapshot = api.state()
        assertTrue(snapshot.profileReady)
        assertNull(snapshot.tokens.total)
        assertEquals(listOf("нет"), snapshot.choices)
    }

    @Test
    fun logoutClearsDeviceEvenWhenRemoteFails() = runTest {
        tokens.save("stored")
        val api = FitApi(HttpClient(testEngine { respondError(HttpStatusCode.BadGateway) }), tokens)
        assertContains(assertFailsWith<ApiError> { api.logout() }.explanation, "выход выполнен")
        assertFalse(api.signedIn)
    }
}
