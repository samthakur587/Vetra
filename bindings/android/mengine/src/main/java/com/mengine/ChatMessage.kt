package com.mengine

/**
 * Single chat turn passed to [LlmEngine.generateStream].
 *
 * @property role Standard chat role: `"system"`, `"user"`, or `"assistant"`.
 * @property content UTF-8 message content.
 */
data class ChatMessage(
    val role: String,
    val content: String,
)
