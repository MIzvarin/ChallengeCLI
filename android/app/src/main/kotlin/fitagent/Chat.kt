package fitagent

import android.content.Intent
import android.net.Uri
import android.text.util.Linkify
import android.widget.TextView
import android.widget.Toast
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import io.noties.markwon.Markwon
import io.noties.markwon.AbstractMarkwonPlugin
import io.noties.markwon.MarkwonConfiguration
import io.noties.markwon.linkify.LinkifyPlugin
import kotlinx.coroutines.delay

@Composable
internal fun Markdown(text: String) {
    val context = LocalContext.current
    val renderer = remember(context) {
        Markwon.builder(context)
            .usePlugin(LinkifyPlugin.create(Linkify.WEB_URLS))
            .usePlugin(object : AbstractMarkwonPlugin() {
                override fun configureConfiguration(builder: MarkwonConfiguration.Builder) {
                    builder.linkResolver { _, target ->
                        val uri = Uri.parse(target)
                        if (uri.scheme == "https" && !uri.host.isNullOrBlank()) {
                            runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, uri)) }
                                .onFailure {
                                    Toast.makeText(context, "Установите браузер для открытия ссылки.", Toast.LENGTH_SHORT).show()
                                }
                        }
                    }
                }
            }).build()
    }
    AndroidView(
        factory = {
            TextView(it).apply {
                setTextColor(Ink.toArgb())
                setLinkTextColor(Pine.toArgb())
                textSize = 16f
                setLineSpacing(0f, 1.16f)
                setTextIsSelectable(true)
            }
        },
        update = {
            if (it.tag != text) {
                renderer.setMarkdown(it, text)
                it.tag = text
            }
        }
    )
}

@Composable
private fun Bubble(message: Message) {
    val user = message.role == "user"
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = if (user) Arrangement.End else Arrangement.Start
    ) {
        Surface(
            modifier = Modifier.fillMaxWidth(if (user) .86f else 1f),
            border = BorderStroke(1.dp, if (user) Pine else Border),
            color = if (user) Pine else Color.White,
            shape = RoundedCornerShape(
                topStart = 20.dp, topEnd = 20.dp,
                bottomStart = if (user) 20.dp else 4.dp,
                bottomEnd = if (user) 4.dp else 20.dp
            )
        ) {
            Column(Modifier.padding(16.dp)) {
                Text(
                    if (user) "Вы" else "FitAgent", fontWeight = FontWeight.Bold,
                    fontSize = 13.sp, color = if (user) Lime else Pine
                )
                Spacer(Modifier.height(6.dp))
                if (user) Text(message.content, color = Color.White) else Markdown(message.content)
            }
        }
    }
}

@Composable
private fun Loading() {
    var seconds by remember { mutableIntStateOf(0) }
    LaunchedEffect(Unit) {
        while (true) {
            delay(1000)
            seconds++
        }
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
        Text("Ждём ответ · $seconds с", Modifier.padding(start = 10.dp), color = Muted)
    }
}

@Composable
private fun rememberAutoScroll(items: List<*>, pending: String? = null): LazyListState {
    val list = rememberLazyListState()
    LaunchedEffect(items, pending) {
        // A pending message is followed by the loading indicator.
        if (pending != null) list.scrollToItem(items.size + 1)
        else if (items.isNotEmpty()) list.scrollToItem(items.lastIndex)
    }
    return list
}

@Composable
private fun ColumnScope.LogPanel(state: Snapshot) {
    Column(Modifier.fillMaxWidth().weight(.47f).background(Soft).padding(10.dp)) {
        Text(
            "Вход  ${state.tokens.input ?: "?"}   ·   Выход  ${state.tokens.output ?: "?"}   ·   Всего  ${state.tokens.total ?: "?"}",
            color = Pine, fontWeight = FontWeight.Bold, fontSize = 13.sp
        )
        HorizontalDivider(Modifier.padding(vertical = 5.dp), color = Border)
        LazyColumn(state = rememberAutoScroll(state.logs)) {
            items(state.logs) { Text(it, fontSize = 12.sp, lineHeight = 17.sp) }
        }
    }
}

private val profileSuggestions = listOf(
    "Рацион" to "/plan", "Тренировка" to "/training", MemoryAction,
    "Корзина" to LastCartCommand, HelpAction
)

@Composable
internal fun Chat(session: Session, state: Snapshot, logs: Boolean, submit: (String) -> Unit) {
    val pending = session.pending
    val messages = state.messages
    Column(Modifier.fillMaxSize()) {
        LazyColumn(
            state = rememberAutoScroll(messages, pending),
            modifier = Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(16.dp, 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            items(messages) { Bubble(it) }
            if (pending != null) {
                item { Bubble(Message("user", pending)) }
                item { Loading() }
            } else if (session.busy) item { LinearProgressIndicator(Modifier.fillMaxWidth()) }
        }
        if (logs) LogPanel(state)
        val suggestions = when {
            state.choices.isNotEmpty() -> state.choices.map { it to it }
            state.profileReady -> profileSuggestions
            else -> emptyList()
        }
        if (suggestions.isNotEmpty()) {
            LazyRow(
                contentPadding = PaddingValues(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(suggestions) { (label, command) ->
                    SuggestionChip(
                        onClick = { submit(command) }, label = { Text(label, color = Pine) },
                        enabled = session.canSend(command), shape = CircleShape,
                        colors = SuggestionChipDefaults.suggestionChipColors(containerColor = Soft)
                    )
                }
            }
        }
        if (!session.busy && session.failedMessage == session.draft.trim() && !session.canSend(session.draft)) {
            Text(
                "Повтор станет доступен после паузы. Сообщение не отправится автоматически.",
                Modifier.padding(horizontal = 16.dp), color = Muted, style = MaterialTheme.typography.bodySmall
            )
        }
        Row(
            Modifier.fillMaxWidth().padding(12.dp, 6.dp, 12.dp, 10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedTextField(
                value = session.draft, onValueChange = { session.draft = it },
                modifier = Modifier.weight(1f), maxLines = 4, shape = RoundedCornerShape(24.dp),
                placeholder = { Text("Ваше сообщение") },
                colors = OutlinedTextFieldDefaults.colors(unfocusedBorderColor = Border, unfocusedContainerColor = Color.White)
            )
            FilledIconButton(
                { submit(session.draft) }, Modifier.size(50.dp),
                enabled = session.canSend(session.draft)
            ) {
                if (session.failedMessage == session.draft.trim()) Icon(Icons.Default.Refresh, "Повторить отправку")
                else Icon(Icons.AutoMirrored.Filled.Send, "Отправить")
            }
        }
    }
}
