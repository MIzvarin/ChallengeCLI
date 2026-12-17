package fitagent

import androidx.activity.compose.setContent
import androidx.compose.ui.test.*
import androidx.lifecycle.ViewModelProvider
import org.junit.Assert.assertEquals
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class SignInTest {
    @get:Rule val ui = createAndroidComposeRule<MainActivity>()

    @Test
    fun registrationExplainsPrivacyAndValidatesInput() {
        ui.waitUntil(10_000) {
            ui.onAllNodes(hasText("Создать аккаунт") and isEnabled()).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Создать аккаунт").performScrollTo().performClick()
        ui.onNodeWithText("DeepSeek через OpenCode Go", substring = true).assertExists()
        ui.onNodeWithText("GPT 6 Luna", substring = true).assertExists()
        ui.onNodeWithText("до 30 дней", substring = true).assertExists()
        ui.onNodeWithText("Зарегистрироваться").performScrollTo().performClick()
        ui.waitUntil(10_000) {
            ui.onAllNodesWithText("Логин должен", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Уже есть аккаунт? Войти").performScrollTo().performClick()
        ui.onNodeWithText("Вход в FitAgent").assertExists()
    }

    @Test
    fun onboardingChoiceAndProgressPages() {
        val state = Snapshot(
            messages = listOf(Message("assistant", "**Есть ли аллергии?**")),
            profile = "", progress = listOf(Measurement("2026-12-15", 81.5)),
            logs = emptyList(), tokens = Usage(null, null, null, listOf(null)), choices = listOf("нет")
        )
        var answer = ""
        ui.runOnIdle {
            val session = ViewModelProvider(ui.activity)[Session::class.java]
            ui.activity.setContent { Chat(session, state, logs = false) { answer = it } }
        }
        ui.onNodeWithText("нет").performClick()
        ui.runOnIdle {
            assertEquals("нет", answer)
            ui.activity.setContent { Progress(state.progress) }
        }
        ui.onNodeWithText("Динамика веса").assertExists()
        ui.runOnIdle { ui.activity.setContent { TokensScreen(state.tokens) } }
        ui.onNodeWithText("Пока нет данных для графика.").assertExists()
    }
}
