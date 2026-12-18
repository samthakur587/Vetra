package com.mengine

/**
 * Real-time native hardware execution metadata reported directly by MEngine.
 */
data class LlmRuntimeInfo(
    val resolvedBackend: LlmBackend,
    val activeThreads: Int,
    val logicalCores: Int,
    val bigCores: Int,
    val gpuMemoryMb: Double,
    val deviceName: String,
)
