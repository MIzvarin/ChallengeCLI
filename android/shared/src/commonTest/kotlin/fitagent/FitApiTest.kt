package fitagent

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.*
import io.ktor.http.*
import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import kotlinx.serialization.json.*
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
        assertEquals("Измени рост на 180 см", chatBody(engine)["text"]?.jsonPrimitive?.content)
        assertEquals(saved, api.state("/confirm 42").messages.single().content)
        assertEquals(3, engine.requestHistory.size)
        assertEquals("/confirm 42", chatBody(engine)["text"]?.jsonPrimitive?.content)
    }

    private suspend fun chatBody(engine: MockEngine) =
        Json.parseToJsonElement(engine.requestHistory.last().body.toByteArray().decodeToString()).jsonObject

    @Test
    fun retriesSameMessageAcrossRefreshAndPollingUntilSuccess() = runTest {
        val statuses = listOf(
            HttpStatusCode.GatewayTimeout, HttpStatusCode.Conflict, HttpStatusCode.OK, HttpStatusCode.OK
        ).iterator()
        val engine = testEngine { request ->
            when (request.url.encodedPath) {
                "/api/auth/login" -> respondOk(login)
                "/api/chat" -> {
                    assertNull(request.headers["X-Chat-Open"])
                    respond(state, statuses.next())
                }
                "/api/state" -> respondOk(state)
                else -> error("Неожиданный запрос")
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", false)
        assertContains(assertFailsWith<ApiError> { api.state("Тест") }.explanation, "Время обработки истекло")
        val body = chatBody(engine)
        assertTrue(body.getValue("localId").jsonPrimitive.content.matches(
            Regex("[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
        ))
        api.state()
        assertEquals("1", engine.requestHistory.last().headers["X-Chat-Open"])
        api.state(open = false)
        assertNull(engine.requestHistory.last().headers["X-Chat-Open"])
        assertFailsWith<ApiError> { api.state("Тест") }
        assertEquals(body, chatBody(engine))
        api.state("Тест")
        assertEquals(body, chatBody(engine))
        api.state("Тест")
        assertNotEquals(body, chatBody(engine))
    }

    @Test
    fun finalConflictResetsLocalId() = runTest {
        val engine = testEngine {
            if (it.url.encodedPath == "/api/auth/login") respondOk(login)
            else respond("""{"detail":"Проверьте чат."}""", HttpStatusCode.Conflict, headersOf("X-Chat-Final", "1"))
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", false)
        assertFailsWith<ApiError> { api.state("Тест") }
        val body = chatBody(engine)
        assertFailsWith<ApiError> { api.state("Тест") }
        assertNotEquals(body, chatBody(engine))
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
        assertContentEquals(engine.requestHistory[1].body.toByteArray(), engine.requestHistory[3].body.toByteArray())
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
    fun showsLimitAndQueueDetailsWithoutReplayingTheRequest() = runTest {
        val cases = listOf(
            HttpStatusCode.TooManyRequests to "Лимит запросов исчерпан. Повторите через 2 минуты.",
            HttpStatusCode.TooManyRequests to "Дневной бюджет исчерпан. Доступ восстановится в 00:00 МСК.",
            HttpStatusCode.ServiceUnavailable to "Очередь заполнена. Повторите через 2 минуты.",
        )
        val replies = cases.iterator()
        val engine = testEngine {
            if (it.url.encodedPath == "/api/auth/login") respondOk(login)
            else {
                val (status, detail) = replies.next()
                respond("""{"detail":"$detail"}""", status, headersOf(HttpHeaders.RetryAfter, "120"))
            }
        }
        val api = FitApi(HttpClient(engine), tokens)
        api.authenticate("user", "some-password", false)
        for ((_, message) in cases) {
            val failure = assertFailsWith<ApiError> { api.state("Как дела?") }
            assertEquals(message, failure.explanation)
            assertEquals(120, failure.retryAfter)
        }
        assertEquals(4, engine.requestHistory.size)
    }

    @Test
    fun manualRetryKeepsLocalIdAfterQueueRejectionOrTimeoutAndStateRefresh() = runTest {
        val cases = listOf(
            HttpStatusCode.ServiceUnavailable to "Очередь заполнена. Повторите запрос через минуту.",
            HttpStatusCode.GatewayTimeout to
                "Время обработки истекло. Обновите чат и проверьте результат перед повторной отправкой.",
        )
        for ((status, message) in cases) {
            var sends = 0
            val engine = testEngine { request ->
                when (request.url.encodedPath) {
                    "/api/auth/login" -> respondOk(login)
                    "/api/state" -> respondOk(state)
                    "/api/chat" -> if (++sends == 1) {
                        val content = if (status == HttpStatusCode.GatewayTimeout) "<h1>Gateway Timeout</h1>"
                            else """{"detail":"$message"}"""
                        respond(content, status, headersOf(HttpHeaders.RetryAfter, "60"))
                    } else respondOk(state)
                    else -> error("Неожиданный запрос")
                }
            }
            val api = FitApi(HttpClient(engine), tokens)
            api.authenticate("user", "some-password", false)
            val failure = assertFailsWith<ApiError> { api.state("Принять") }
            assertEquals(message, failure.explanation)
            assertEquals(60, failure.retryAfter)
            val initial = chatBody(engine)
            assertTrue(initial.getValue("localId").jsonPrimitive.content.isNotBlank())
            api.state()
            delay(60_000)
            assertEquals(1, sends)
            api.state("Принять")
            assertEquals(2, sends)
            assertEquals(initial, chatBody(engine))
        }
    }

    @Test
    fun rejectsTechnicalOverloadMessageAndInvalidRetryInterval() = runTest {
        tokens.save("valid")
        val engine = testEngine {
            if (it.url.encodedPath == "/api/auth/refresh") respondOk(login)
            else respond(
                """{"detail":"Ошибка Traceback secret"}""", HttpStatusCode.ServiceUnavailable,
                headersOf(HttpHeaders.RetryAfter, "-1")
            )
        }
        val error = assertFailsWith<ApiError> { FitApi(HttpClient(engine), tokens).state("Тест") }
        assertEquals("Сервис временно недоступен. Повторите попытку позже.", error.explanation)
        assertEquals(0, error.retryAfter)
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
