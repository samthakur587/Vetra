package com.mengine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.util.concurrent.atomic.AtomicLong

/**
 * Native execution backend selector matching `llm_backend` in `include/llm/llm.h`.
 */
enum class LlmBackend(val nativeId: Int) {
    AUTO(0),
    CPU_REF(1),
    CPU(2),
    VULKAN(3),
}

/**
 * High-level Kotlin wrapper around MEngine's native C inference engine (`libllm_jni.so`).
 *
 * Construct off the main thread (e.g. inside `withContext(Dispatchers.IO)`), stream tokens via
 * [generateStream], cancel mid-generation via [cancel], and call [close] when done.
 *
 * @param modelPath Absolute file path to a `.llmpk` v1 or v2 model on disk (mmap'd zero-copy).
 * @param nThreads Number of worker threads (`0` = auto big-core count).
 * @param maxCtx Maximum context length (`0` = engine default).
 * @param backend Execution backend ([LlmBackend.AUTO] selects the optimized NEON/dotprod/i8mm CPU backend).
 */
class LlmEngine(
    modelPath: String,
    nThreads: Int = 0,
    maxCtx: Int = 2048,
    backend: LlmBackend = LlmBackend.AUTO,
) : Closeable {

    companion object {
        private const val LLM_OK = 0
        private const val LLM_ERR_CANCELLED = -6

        init {
            System.loadLibrary("llm_jni")
        }
    }

    private val nativeHandle = AtomicLong(0L)

    init {
        val handle = nativeCreate(modelPath, nThreads, maxCtx, backend.nativeId)
        require(handle != 0L) { "MEngine failed to load .llmpk model at: $modelPath" }
        nativeHandle.set(handle)
    }

    /**
     * Internal JNI callback interface. Kept intact by `consumer-rules.pro`.
     */
    fun interface TokenListener {
        fun onTokenBytes(utf8: ByteArray): Boolean
    }

    /**
     * Internal JNI callback interface for synthetic prefill+decode benchmarks.
     * phase: 0 = prefilling, 1 = decoding.
     */
    fun interface BenchmarkListener {
        fun onProgress(phase: Int, completedTokens: Int, totalTokens: Int, liveTokPerSec: Double): Boolean
    }

    /**
     * Streams generated UTF-8 text chunks as a cold [Flow] running on [Dispatchers.IO].
     * Cancelling the collecting coroutine automatically invokes [cancel].
     */
    fun generateStream(
        messages: List<ChatMessage>,
        params: GenerationParams = GenerationParams(),
    ): Flow<String> = callbackFlow {
        val handle = nativeHandle.get()
        check(handle != 0L) { "LlmEngine has already been closed" }

        val messagesJson = JSONArray().apply {
            for (msg in messages) {
                put(
                    JSONObject()
                        .put("role", msg.role)
                        .put("content", msg.content)
                )
            }
        }.toString()

        val rc = nativeGenerate(
            handle = handle,
            messagesJson = messagesJson,
            maxNewTokens = params.maxNewTokens,
            temperature = params.temperature,
            topK = params.topK,
            topP = params.topP,
            repetitionPenalty = params.repetitionPenalty,
            seed = params.seed,
            listener = TokenListener { bytes ->
                trySend(String(bytes, Charsets.UTF_8)).isSuccess
            },
        )

        if (rc != LLM_OK && rc != LLM_ERR_CANCELLED) {
            close(IllegalStateException("MEngine llm_generate failed with status code $rc"))
        } else {
            close()
        }

        awaitClose {
            val h = nativeHandle.get()
            if (h != 0L) {
                nativeCancel(h)
            }
        }
    }.flowOn(Dispatchers.IO)

    /**
     * Runs an exact synthetic prefill + decode benchmark (ignores EOS so exact token counts are measured).
     * Must be invoked off the main thread (e.g. `withContext(Dispatchers.IO)`).
     */
    fun runBenchmark(
        prefillTokens: Int,
        decodeTokens: Int,
        onProgress: ((phase: Int, completed: Int, total: Int, liveTokPerSec: Double) -> Boolean)? = null,
    ): LlmStats {
        val handle = nativeHandle.get()
        check(handle != 0L) { "LlmEngine has already been closed" }

        val listener = onProgress?.let { cb ->
            BenchmarkListener { phase, completed, total, liveTps ->
                cb(phase, completed, total, liveTps)
            }
        }
        val arr = nativeRunBenchmark(handle, prefillTokens, decodeTokens, listener)
            ?: throw IllegalStateException("MEngine benchmark returned null")
        val rc = arr[0].toInt()
        if (rc == LLM_ERR_CANCELLED) {
            throw kotlinx.coroutines.CancellationException("Benchmark cancelled")
        }
        if (rc != LLM_OK) {
            throw IllegalStateException("MEngine benchmark failed with status code $rc")
        }
        return LlmStats(
            ttftMs = arr[1],
            prefillTokPerSec = arr[2],
            decodeTokPerSec = arr[3],
            promptTokens = arr[4].toInt(),
            generatedTokens = arr[5].toInt(),
            rssMb = arr[6],
        )
    }

    /**
     * Thread-safe cancellation signal. Safe to call from the UI thread while [generateStream] is running.
     */
    fun cancel() {
        val handle = nativeHandle.get()
        if (handle != 0L) {
            nativeCancel(handle)
        }
    }

    /**
     * Returns performance and RSS memory stats from the most recent generation.
     */
    fun getStats(): LlmStats {
        val handle = nativeHandle.get()
        if (handle == 0L) {
            return LlmStats(0.0, 0.0, 0.0, 0, 0, 0.0)
        }
        val a = nativeGetStats(handle)
        return LlmStats(
            ttftMs = a[0],
            prefillTokPerSec = a[1],
            decodeTokPerSec = a[2],
            promptTokens = a[3].toInt(),
            generatedTokens = a[4].toInt(),
            rssMb = a[5],
        )
    }

    /**
     * Returns the actual active compute backend (CPU vs Vulkan GPU), thread topology,
     * GPU allocation, and hardware accelerator name directly from native MEngine.
     */
    fun getRuntimeInfo(): LlmRuntimeInfo {
        val handle = nativeHandle.get()
        if (handle == 0L) {
            return LlmRuntimeInfo(LlmBackend.CPU, 0, 0, 0, 0.0, "Idle")
        }
        val arr = nativeGetRuntimeInfo(handle)
        val backendId = arr.getOrNull(0)?.toIntOrNull() ?: LlmBackend.CPU.nativeId
        val resolved = LlmBackend.entries.firstOrNull { it.nativeId == backendId } ?: LlmBackend.CPU
        val gpuBytes = arr.getOrNull(4)?.toLongOrNull() ?: 0L
        return LlmRuntimeInfo(
            resolvedBackend = resolved,
            activeThreads = arr.getOrNull(1)?.toIntOrNull() ?: 0,
            logicalCores = arr.getOrNull(2)?.toIntOrNull() ?: 0,
            bigCores = arr.getOrNull(3)?.toIntOrNull() ?: 0,
            gpuMemoryMb = gpuBytes / (1024.0 * 1024.0),
            deviceName = arr.getOrNull(5) ?: "Unknown",
        )
    }

    /**
     * Releases all native memory (KV cache, scratch arena, threadpool, and mmap'd model).
     * Do not call while [generateStream] is actively executing; call [cancel] and await completion first.
     */
    override fun close() {
        val handle = nativeHandle.getAndSet(0L)
        if (handle != 0L) {
            nativeDestroy(handle)
        }
    }

    private external fun nativeCreate(
        modelPath: String,
        nThreads: Int,
        maxCtx: Int,
        backend: Int,
    ): Long

    private external fun nativeGenerate(
        handle: Long,
        messagesJson: String,
        maxNewTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        repetitionPenalty: Float,
        seed: Long,
        listener: TokenListener,
    ): Int

    private external fun nativeCancel(handle: Long)
    private external fun nativeRunBenchmark(
        handle: Long,
        prefillTokens: Int,
        decodeTokens: Int,
        listener: BenchmarkListener?,
    ): DoubleArray?
    private external fun nativeGetStats(handle: Long): DoubleArray
    private external fun nativeGetRuntimeInfo(handle: Long): Array<String>
    private external fun nativeDestroy(handle: Long)
}
