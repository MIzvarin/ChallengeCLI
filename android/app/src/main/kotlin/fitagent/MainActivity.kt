package fitagent

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.*
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.*
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import fitagent.android.R
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.delay

internal val Pine = Color(0xFF10483B)
internal val Lime = Color(0xFFC6F773)
internal val Paper = Color(0xFFF9F8F3)
internal val Muted = Color(0xFF546960)
internal val Border = Color(0xFFDCE4DB)
internal val Ink = Color(0xFF102E27)
internal val Soft = Color(0xFFE9F2E6)

class MainActivity : ComponentActivity() {
    private val session by viewModels<Session>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(
                colorScheme = lightColorScheme(
                    primary = Pine, onPrimary = Color.White, secondary = Pine,
                    secondaryContainer = Lime, onSecondaryContainer = Pine,
                    background = Paper, surface = Paper, onBackground = Ink, onSurface = Ink,
                    outline = Muted, surfaceContainer = Color.White,
                )
            ) {
                Surface(Modifier.fillMaxSize()) {
                    Column(
                        Modifier.safeDrawingPadding().imePadding(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        if (session.active) Workspace(session) else SignIn(session)
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (session.active) session.refresh(silent = true, open = true)
    }
}

@Composable
private fun Brand() {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Image(painterResource(R.drawable.brand), null, Modifier.size(36.dp))
        Spacer(Modifier.width(10.dp))
        Text("FitAgent", fontSize = 23.sp, fontWeight = FontWeight.ExtraBold, letterSpacing = (-1).sp, color = Pine)
    }
}

@Composable
private fun Problem(session: Session) {
    session.error?.let { message ->
        Surface(
            color = MaterialTheme.colorScheme.errorContainer, shape = RoundedCornerShape(14.dp),
            modifier = Modifier.fillMaxWidth().padding(8.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(message, Modifier.weight(1f).padding(12.dp))
                IconButton(onClick = { session.error = null }) { Icon(Icons.Default.Close, "Скрыть ошибку") }
            }
        }
    }
}

@Composable
private fun SignIn(session: Session) {
    var register by remember { mutableStateOf(false) }
    var name by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(26.dp),
        verticalArrangement = Arrangement.Center
    ) {
        Brand()
        Spacer(Modifier.height(44.dp))
        Text(
            if (register) "Новый аккаунт" else "Вход в FitAgent",
            fontSize = 31.sp, lineHeight = 38.sp, fontWeight = FontWeight.Bold
        )
        Text(
            if (register) "После регистрации ответьте на вопросы в чате. Приложение для взрослых 18+."
            else "Питание, тренировки и прогресс в одном чате.",
            Modifier.padding(top = 8.dp, bottom = 22.dp), color = Muted
        )
        OutlinedTextField(
            name, { name = it }, Modifier.fillMaxWidth(), label = { Text("Логин") },
            enabled = !session.busy, singleLine = true, shape = RoundedCornerShape(16.dp),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Ascii, imeAction = ImeAction.Next)
        )
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(
            password, { password = it }, Modifier.fillMaxWidth(), label = { Text("Пароль") },
            visualTransformation = PasswordVisualTransformation(), enabled = !session.busy,
            singleLine = true, shape = RoundedCornerShape(16.dp),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password)
        )
        Problem(session)
        Spacer(Modifier.height(20.dp))
        Button(
            { session.enter(name, password, register) },
            Modifier.fillMaxWidth().heightIn(min = 54.dp), enabled = !session.busy
        ) {
            if (session.busy) CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 2.dp)
            else Text(if (register) "Зарегистрироваться" else "Войти", fontSize = 16.sp)
        }
        TextButton(
            {
                register = !register
                password = ""
                session.error = null
            }, Modifier.fillMaxWidth(), enabled = !session.busy
        ) { Text(if (register) "Уже есть аккаунт? Войти" else "Создать аккаунт") }
        Text(
            "Для подготовки ответов данные чата и профиля передаются в DeepSeek через OpenCode Go. " +
                "Для выбора действий и справки используется GPT 6 Luna. " +
                "Поставщик Luna может хранить данные запроса до 30 дней.",
            color = Muted, style = MaterialTheme.typography.bodySmall
        )
    }
}

internal val MemoryAction = "Память" to "/memory"
internal val HelpAction = "Справка" to "/help"
internal const val LastCartCommand = "/plan последняя корзина"

private enum class Page(val title: String) {
    Chat("Чат"), Profile("Профиль"), Progress("Прогресс"), Usage("Токены")
}

@Composable
@OptIn(ExperimentalLayoutApi::class)
private fun ColumnScope.Workspace(session: Session) {
    var page by remember { mutableStateOf(Page.Chat) }
    var menu by remember { mutableStateOf(false) }
    var logs by remember { mutableStateOf(false) }
    val state = session.snapshot
    BackHandler(page != Page.Chat || logs) {
        if (page != Page.Chat) page = Page.Chat else logs = false
    }
    fun submit(text: String) {
        when (text.trim()) {
            "/profile" -> page = Page.Profile
            "/progress" -> page = Page.Progress
            "/tokens" -> page = Page.Usage
            "/logs" -> { page = Page.Chat; logs = !logs }
            else -> {
                page = Page.Chat
                session.send(text)
                return
            }
        }
        if (session.draft == text) session.draft = ""
    }
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Brand()
        Spacer(Modifier.weight(1f))
        IconButton({ session.refresh() }, enabled = !session.busy) {
            Icon(Icons.Default.Refresh, "Обновить")
        }
        Box {
            IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, "Действия") }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                listOf(
                    "Расход токенов" to "/tokens", (if (logs) "Скрыть журнал" else "Журнал") to "/logs",
                    MemoryAction, "Архив" to "/memory archive",
                    "Последняя корзина" to LastCartCommand, HelpAction
                ).forEach { (label, command) ->
                    DropdownMenuItem({ Text(label) }, onClick = {
                        menu = false
                        submit(command)
                    }, enabled = session.canSend(command) && state != null)
                }
                HorizontalDivider()
                DropdownMenuItem({ Text("Выйти из аккаунта") }, onClick = {
                    menu = false
                    session.logout()
                }, enabled = !session.busy)
            }
        }
    }
    Problem(session)
    if (state == null) {
        Box(Modifier.fillMaxWidth().weight(1f), contentAlignment = Alignment.Center) {
            if (session.busy) CircularProgressIndicator()
            else Button({ session.refresh() }) { Text("Повторить загрузку") }
        }
        return
    }
    Box(Modifier.fillMaxWidth().weight(1f)) {
        when (page) {
            Page.Chat -> Chat(session, state, logs, ::submit)
            Page.Profile -> Profile(state.profile)
            Page.Progress -> Progress(state.progress)
            Page.Usage -> TokensScreen(state.tokens)
        }
    }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val interval = if (logs && page == Page.Chat) 2_000L else 15_000L
    LaunchedEffect(lifecycle, interval) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            while (true) {
                delay(interval)
                session.refresh(silent = true)
            }
        }
    }
    if (!WindowInsets.isImeVisible) {
        NavigationBar(containerColor = Color.White, tonalElevation = 0.dp) {
            listOf(
                Page.Chat to Icons.Default.Edit, Page.Progress to Icons.Default.DateRange,
                Page.Profile to Icons.Default.Person
            ).forEach { (item, icon) ->
                NavigationBarItem(
                    selected = item == page, onClick = { page = item },
                    icon = { Icon(icon, null) }, label = { Text(item.title) }
                )
            }
        }
    }
}
