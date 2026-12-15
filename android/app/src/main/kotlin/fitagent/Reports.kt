package fitagent

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
private fun Title(label: String) {
    Text(label, fontWeight = FontWeight.Bold, fontSize = 26.sp, color = Pine)
}

@Composable
private fun Report(title: String, content: LazyListScope.() -> Unit) {
    LazyColumn(
        Modifier.fillMaxSize(), contentPadding = PaddingValues(18.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item { Title(title) }
        content()
    }
}

@Composable
private fun ReportRow(label: String, value: String, weight: FontWeight) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label)
        Text(value, fontWeight = weight)
    }
}

@Composable
internal fun Profile(markdown: String) {
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Title("Профиль и цель")
        Text("Для изменений напишите в чат.", color = Muted)
        Surface(
            Modifier.fillMaxWidth(), shape = RoundedCornerShape(22.dp),
            color = Color.White, border = BorderStroke(1.dp, Border)
        ) {
            Column(Modifier.padding(18.dp)) {
                Markdown(markdown.ifBlank { "Завершите опрос в чате, чтобы увидеть свой профиль." })
            }
        }
    }
}

@Composable
private fun Chart(values: List<Double?>, start: String, end: String, scaleFromZero: Boolean) {
    val known = values.filterNotNull()
    if (known.isEmpty()) {
        Text("Пока нет данных для графика.", color = Muted)
        return
    }
    val low = if (scaleFromZero) 0.0 else known.min()
    val high = known.max()
    val range = high - low
    val decimals = if (scaleFromZero) 0 else 1
    val label = { number: Double -> "%.${decimals}f".format(number) }
    Surface(
        color = Color.White, shape = RoundedCornerShape(22.dp),
        border = BorderStroke(1.dp, Border)
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            Text(label(high), color = Pine, fontSize = 13.sp)
            Canvas(Modifier.fillMaxWidth().height(135.dp).padding(5.dp)) {
                for (i in 0..4) {
                    val y = size.height * i / 4
                    drawLine(Border, Offset(0f, y), Offset(size.width, y), strokeWidth = 1.dp.toPx())
                }
                var previous: Offset? = null
                values.forEachIndexed { index, value ->
                    val x = if (values.size == 1) size.width / 2 else size.width * index / values.lastIndex
                    if (value == null) {
                        drawLine(Muted, Offset(x, 0f), Offset(x, size.height), strokeWidth = 1.dp.toPx())
                        previous = null
                    } else {
                        val fraction = if (range == 0.0) .5 else (value - low) / range
                        val point = Offset(x, size.height * (1f - fraction.toFloat()))
                        previous?.let { drawLine(Pine, it, point, 2.5.dp.toPx(), StrokeCap.Round) }
                        drawCircle(Pine, if (values.size > 60) 1.dp.toPx() else 4.dp.toPx(), point)
                        previous = point
                    }
                }
            }
            Text(label(low), color = Pine, fontSize = 13.sp)
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(start, color = Muted, fontSize = 12.sp)
                if (values.size > 1) Text(end, color = Muted, fontSize = 12.sp)
            }
        }
    }
}

@Composable
internal fun Progress(history: List<Measurement>) {
    val data = history.sortedBy { it.date }.takeLast(30)
    Report("Динамика веса") {
        if (data.isEmpty()) {
            item { Text("Сообщите свой вес в чате, чтобы начать отслеживать прогресс.", color = Muted) }
        } else {
            item {
                Text("Последнее измерение", color = Muted, fontSize = 13.sp)
                Text("${data.last().weight} кг", fontWeight = FontWeight.Bold, fontSize = 32.sp)
            }
            item { Chart(data.map { it.weight }, data.first().date, data.last().date, false) }
            items(data.asReversed()) {
                ReportRow(it.date, "${it.weight} кг", FontWeight.SemiBold)
                HorizontalDivider(Modifier.padding(top = 12.dp), color = Border)
            }
        }
    }
}

@Composable
internal fun TokensScreen(tokens: Usage) {
    val points = tokens.points
    Report("Расход токенов") {
        item {
            Column(Modifier.fillMaxWidth().background(Pine, RoundedCornerShape(22.dp)).padding(18.dp)) {
                Text("Всего", color = Color.White)
                Text("${tokens.total ?: "?"}", fontWeight = FontWeight.Bold, fontSize = 32.sp, color = Lime)
                Text("Вход  ${tokens.input ?: "?"}    ·    Выход  ${tokens.output ?: "?"}", color = Color.White)
            }
        }
        item {
            Text("Накопленный расход по обращениям", fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(10.dp))
            Chart(points.map { it?.toDouble() }, "№ 1", "№ ${points.size}", true)
        }
        if (points.any { it == null }) {
            item { Text("? и вертикальные отметки показывают неполные данные.", color = Muted) }
        }
        items(points.size) { index ->
            val number = points.size - index
            ReportRow("Обращение № $number", "${points[number - 1] ?: "?"}", FontWeight.Bold)
        }
    }
}
