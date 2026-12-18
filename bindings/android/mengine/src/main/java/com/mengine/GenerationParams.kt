package com.mengine

/**
 * Sampling and generation parameters for a single call to [LlmEngine.generateStream].
 */
data class GenerationParams(
    val maxNewTokens: Int = 256,
    /** Set to `<= 0f` for deterministic greedy decoding. */
    val temperature: Float = 0.7f,
    /** Set to `<= 0` to disable top-k filtering. */
    val topK: Int = 40,
    /** Set to `<= 0f` or `>= 1f` to disable nucleus (top-p) sampling. */
    val topP: Float = 0.9f,
    /** Set to `1.0f` to disable repetition penalty. */
    val repetitionPenalty: Float = 1.1f,
    val seed: Long = 42L,
)
