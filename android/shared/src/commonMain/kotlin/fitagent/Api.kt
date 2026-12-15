package fitagent

import io.ktor.client.HttpClient
import io.ktor.client.request.*
import io.ktor.client.statement.*
import io.ktor.http.*
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.*
import kotlinx.serialization.json.*

@Serializable
data class Message(val role: String, val content: String)

@Serializable
data class Measurement(val date: String, val weight: Double)

@Serializable
data class Usage(
    val input: Long?,
    val output: Long?,
    val total: Long?,
    val points: List<Long?>,
)

@Serializable
data class Snapshot(
    val messages: List<Message>,
    val profile: String,
    @SerialName("profile_ready") val profileReady: Boolean = false,
    val progress: List<Measurement>,
    val logs: List<String>,
    val tokens: Usage,
    val choices: List<String>,
)

@Serializable
private class Tokens(
    @SerialName("access_token") val access: String,
    @SerialName("refresh_token") val refresh: String,
)

interface TokenStore {
    fun read(): String?
    fun save(token: String?)
}

// Match Python len() and the web client's Array.from for supplementary characters.
private fun String.codePointCount(): Int = length - indices.count { i ->
    i > 0 && this[i].isLowSurrogate() && this[i - 1].isHighSurrogate()
}

fun credentialsError(username: String, password: String): String? = when {
    !Regex("[A-Za-z0-9._-]{3,64}").matches(username) ->
        "Логин должен содержать 3–64 символа. Используйте латиницу, цифры, точку, дефис или подчёркивание."
    password.isBlank() || password.codePointCount() !in 8..128 -> "Введите пароль длиной от 8 до 128 символов."
    else -> null
}

class ApiError(val explanation: String) : Exception(explanation)

/** Serialize refresh rotations and writes, including state polling during a chat request. */
class FitApi(private val client: HttpClient, private val store: TokenStore) {
    private val format = Json { ignoreUnknownKeys = true }
    private val mutex = Mutex()
    private var access: String? = null
    private val root = "https://109.120.178.182/api/"
    val signedIn: Boolean get() = access != null || store.read() != null

    private suspend fun call(
        path: String, body: Map<String, String>?, bearer: String? = null,
    ): HttpResponse = client.request(root + path) {
        if (body != null) {
            method = HttpMethod.Post
            contentType(ContentType.Application.Json)
            setBody(format.encodeToString(body))
        }
        bearer?.let { bearerAuth(it) }
    }

    private suspend inline fun <reified T> parse(response: HttpResponse): T {
        val content = response.bodyAsText()
        if (!response.status.isSuccess()) {
            val detail = if (response.status.value in 400..499) {
                runCatching { format.parseToJsonElement(content).jsonObject["detail"]?.jsonPrimitive?.content }
                    .getOrNull()?.takeIf { it.length <= 500 && it.any { c -> c in 'А'..'я' } }
            } else null
            throw ApiError(detail ?: "Не удалось выполнить запрос. Повторите позже.")
        }
        return format.decodeFromString(content)
    }

    private suspend fun accept(response: HttpResponse) {
        val pair = parse<Tokens>(response)
        store.save(pair.refresh)
        access = pair.access
    }

    suspend fun authenticate(username: String, password: String, register: Boolean) = mutex.withLock {
        credentialsError(username, password)?.let { throw ApiError(it) }
        val route = if (register) "auth/register" else "auth/login"
        accept(call(route, mapOf("username" to username, "password" to password)))
    }

    private fun clearTokens() {
        access = null
        store.save(null)
    }

    private fun expired(): Nothing {
        clearTokens()
        throw ApiError("Сеанс завершён. Войдите снова.")
    }

    private suspend fun renew() {
        val token = store.read() ?: expired()
        val response = call("auth/refresh", mapOf("refresh_token" to token))
        if (response.status.value in listOf(401, 403)) expired()
        accept(response)
    }

    suspend fun state(text: String? = null): Snapshot = mutex.withLock {
        val body = text?.let {
            if (it.isBlank()) throw ApiError("Введите сообщение.")
            if (it.codePointCount() > 8000) throw ApiError("Сократите сообщение до 8000 символов.")
            mapOf("text" to it)
        }
        val path = if (text == null) "state" else "chat"
        val restored = access == null
        if (restored) renew()
        var response = call(path, body, access)
        if (!restored && response.status == HttpStatusCode.Unauthorized) {
            response.bodyAsText()
            renew()
            response = call(path, body, access)
        }
        if (response.status == HttpStatusCode.Unauthorized) expired()
        parse<Snapshot>(response)
    }

    suspend fun logout() = mutex.withLock {
        val token = store.read()
        clearTokens()
        if (token == null) return@withLock
        val status = try {
            withTimeoutOrNull(12_000) {
                call("auth/logout", mapOf("refresh_token" to token)).status
            }
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            null
        }
        if (status?.isSuccess() != true && status != HttpStatusCode.Unauthorized) {
            throw ApiError("На устройстве выход выполнен. Сервер не подтвердил завершение сеанса.")
        }
    }
}
