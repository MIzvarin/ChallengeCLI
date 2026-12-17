package fitagent

import android.app.Application
import androidx.compose.runtime.*
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.ktor.client.HttpClient
import io.ktor.client.engine.okhttp.OkHttp
import io.ktor.client.plugins.HttpTimeout
import kotlinx.coroutines.*

class Session(app: Application) : AndroidViewModel(app) {
    private val client = HttpClient(OkHttp) {
        followRedirects = false
        install(HttpTimeout) {
            connectTimeoutMillis = 15_000
            socketTimeoutMillis = 365_000
        }
        engine { config { retryOnConnectionFailure(false) } }
    }
    private val api = FitApi(client, DeviceTokens(app))

    var active by mutableStateOf(false)
        private set
    var snapshot by mutableStateOf<Snapshot?>(null)
        private set
    var busy by mutableStateOf(false)
        private set
    var pending by mutableStateOf<String?>(null)
        private set
    var error by mutableStateOf<String?>(null)
    var draft by mutableStateOf("")
    var failedMessage by mutableStateOf<String?>(null)
        private set
    private var waiting by mutableStateOf(false)
    private var cooldown: Job? = null

    fun canSend(message: String): Boolean = !busy && message.isNotBlank() &&
        !(waiting && failedMessage == message.trim())

    init {
        request { if (api.signedIn) api.state() else null }
    }

    fun enter(name: String, password: String, register: Boolean) = request {
        api.authenticate(name.trim(), password, register)
        api.state()
    }

    fun refresh(silent: Boolean = false, open: Boolean = !silent) =
        request(silent = silent) { api.state(open = open) }

    fun send(message: String) {
        val text = message.trim()
        if (!canSend(text)) return
        clearFailure()
        if (message == draft) draft = ""
        request(message = text) { api.state(text) }
    }

    fun logout() = request {
        polling?.cancelAndJoin()
        api.logout()
        null
    }

    private var polling: Job? = null

    private fun clearFailure() {
        cooldown?.cancel()
        waiting = false
        failedMessage = null
    }

    private fun request(
        message: String? = null,
        silent: Boolean = false,
        block: suspend () -> Snapshot?,
    ) {
        if (busy || (silent && polling?.isActive == true)) return
        if (!silent) {
            busy = true
            pending = message
            error = null
        }
        val job = viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.IO) { block() }
                if (!silent || !busy) snapshot = result
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (!silent || (e is ApiError && error == null && !busy)) {
                    error = (e as? ApiError)?.explanation
                        ?: if (message != null)
                            "Нет ответа от FitAgent. Перед повторной отправкой обновите чат и проверьте результат."
                        else "Нет ответа от FitAgent. Проверьте интернет и повторите запрос."
                }
                if (message != null && e is ApiError) e.retryAfter?.let { seconds ->
                    failedMessage = message
                    waiting = seconds > 0
                    cooldown = viewModelScope.launch {
                        delay(seconds * 1000L)
                        waiting = false
                    }
                }
                if (message != null && draft.isEmpty()) draft = message
            } finally {
                active = withContext(Dispatchers.IO) { api.signedIn }
                if (!active) {
                    clearFailure()
                    draft = ""
                    snapshot = null
                }
                if (!silent) {
                    busy = false
                    pending = null
                }
            }
        }
        if (silent) polling = job
    }

    override fun onCleared() = client.close()
}
