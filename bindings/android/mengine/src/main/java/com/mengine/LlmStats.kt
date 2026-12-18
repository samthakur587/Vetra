package com.mengine

/**
 * Runtime performance and memory metrics from the most recent generation.
 */
data class LlmStats(
    val ttftMs: Double,
    val prefillTokPerSec: Double,
    val decodeTokPerSec: Double,
    val promptTokens: Int,
    val generatedTokens: Int,
    val rssMb: Double,
)
