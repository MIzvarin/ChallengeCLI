package fitagent

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** The access token only lives in RAM. The refresh token is bound to this installation. */
class DeviceTokens(context: Context) : TokenStore {
    private val preferences = context.getSharedPreferences("session", Context.MODE_PRIVATE)
    private val alias = "fitagent.refresh"
    private val cipher get() = Cipher.getInstance("AES/GCM/NoPadding")
    private val key by lazy {
        val vault = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        vault.getKey(alias, null) as? SecretKey ?: KeyGenerator
            .getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
            .apply {
                init(
                    KeyGenParameterSpec.Builder(
                        alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
                    ).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                        .build()
                )
            }.generateKey()
    }

    override fun read(): String? {
        val value = preferences.getString(alias, null) ?: return null
        return try {
            val payload = Base64.decode(value, Base64.NO_WRAP)
            val operation = cipher
            operation.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, payload, 0, 12))
            operation.doFinal(payload, 12, payload.size - 12).decodeToString()
        } catch (_: Exception) {
            preferences.edit().remove(alias).apply()
            null
        }
    }

    override fun save(token: String?) {
        val value = token?.let {
            val operation = cipher
            operation.init(Cipher.ENCRYPT_MODE, key)
            val bytes = operation.iv + operation.doFinal(it.encodeToByteArray())
            Base64.encodeToString(bytes, Base64.NO_WRAP)
        }
        check(preferences.edit().putString(alias, value).commit())
    }
}
