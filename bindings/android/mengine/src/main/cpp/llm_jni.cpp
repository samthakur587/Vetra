#include <android/log.h>
#include <jni.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "llm/llm.h"

namespace {

constexpr const char* kLogTag = "MEngineJNI";

struct TokenCallbackContext {
    JNIEnv* env;
    jobject listener;
    jmethodID on_token_bytes;
};

struct BenchCallbackContext {
    JNIEnv* env;
    jobject listener;
    jmethodID on_progress;
};

int on_bench_progress(int32_t phase,
                      int32_t completed,
                      int32_t total,
                      double live_tps,
                      void* user) {
    if (!user) return 0;
    auto* ctx = static_cast<BenchCallbackContext*>(user);
    if (!ctx->listener || !ctx->on_progress) return 0;
    jboolean keep_going = ctx->env->CallBooleanMethod(
        ctx->listener, ctx->on_progress, static_cast<jint>(phase), static_cast<jint>(completed),
        static_cast<jint>(total), static_cast<jdouble>(live_tps));
    if (ctx->env->ExceptionCheck()) {
        ctx->env->ExceptionDescribe();
        ctx->env->ExceptionClear();
        return 1;
    }
    return keep_going ? 0 : 1;
}

int on_engine_token(const char* text, size_t len, void* user) {
    if (!text || len == 0 || !user) return 0;
    auto* ctx = static_cast<TokenCallbackContext*>(user);
    jbyteArray arr = ctx->env->NewByteArray(static_cast<jsize>(len));
    if (!arr) {
        return 1;
    }
    ctx->env->SetByteArrayRegion(arr, 0, static_cast<jsize>(len),
                                 reinterpret_cast<const jbyte*>(text));
    jboolean keep_going = ctx->env->CallBooleanMethod(ctx->listener, ctx->on_token_bytes, arr);
    ctx->env->DeleteLocalRef(arr);

    if (ctx->env->ExceptionCheck()) {
        ctx->env->ExceptionDescribe();
        ctx->env->ExceptionClear();
        return 1;
    }
    return keep_going ? 0 : 1;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_mengine_LlmEngine_nativeCreate(JNIEnv* env,
                                        jobject /*thiz*/,
                                        jstring j_model_path,
                                        jint n_threads,
                                        jint max_ctx,
                                        jint backend) {
    if (!j_model_path) return 0;
    const char* path = env->GetStringUTFChars(j_model_path, nullptr);
    if (!path) return 0;

    llm_config cfg{};
    cfg.model_path = path;
    cfg.n_threads = n_threads;
    cfg.max_ctx = max_ctx;
    cfg.backend = backend;

    llm_engine* eng = llm_create(&cfg);
    if (!eng) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "llm_create failed for model: %s", path);
    }
    env->ReleaseStringUTFChars(j_model_path, path);
    return reinterpret_cast<jlong>(eng);
}

JNIEXPORT jint JNICALL
Java_com_mengine_LlmEngine_nativeGenerate(JNIEnv* env,
                                          jobject /*thiz*/,
                                          jlong handle,
                                          jstring j_messages_json,
                                          jint max_new_tokens,
                                          jfloat temperature,
                                          jint top_k,
                                          jfloat top_p,
                                          jfloat repetition_penalty,
                                          jlong seed,
                                          jobject listener) {
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (!eng || !j_messages_json || !listener) {
        return LLM_ERR_INVALID_ARG;
    }

    jclass cls = env->GetObjectClass(listener);
    if (!cls) return LLM_ERR_INTERNAL;
    jmethodID mid = env->GetMethodID(cls, "onTokenBytes", "([B)Z");
    env->DeleteLocalRef(cls);
    if (!mid) return LLM_ERR_INTERNAL;

    const char* json = env->GetStringUTFChars(j_messages_json, nullptr);
    if (!json) return LLM_ERR_OOM;

    llm_params params{};
    params.max_new_tokens = max_new_tokens;
    params.temperature = temperature;
    params.top_k = top_k;
    params.top_p = top_p;
    params.repetition_penalty = repetition_penalty;
    params.seed = static_cast<uint64_t>(seed);

    TokenCallbackContext ctx{env, listener, mid};
    int rc = llm_generate(eng, json, &params, on_engine_token, &ctx);

    env->ReleaseStringUTFChars(j_messages_json, json);
    return rc;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_mengine_LlmEngine_nativeRunBenchmark(JNIEnv* env,
                                              jobject /*thiz*/,
                                              jlong handle,
                                              jint prefill_tokens,
                                              jint decode_tokens,
                                              jobject listener) {
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (!eng) return nullptr;

    BenchCallbackContext ctx{env, nullptr, nullptr};
    llm_bench_progress_cb cb = nullptr;
    if (listener) {
        jclass cls = env->GetObjectClass(listener);
        if (cls) {
            jmethodID mid = env->GetMethodID(cls, "onProgress", "(IIID)Z");
            env->DeleteLocalRef(cls);
            if (mid) {
                ctx.listener = listener;
                ctx.on_progress = mid;
                cb = on_bench_progress;
            }
        }
    }

    llm_stats st{};
    int rc = llm_run_benchmark(eng, prefill_tokens, decode_tokens, cb, &ctx, &st);

    jdouble values[7] = {
        static_cast<double>(rc),
        st.ttft_ms,
        st.prefill_tok_per_sec,
        st.decode_tok_per_sec,
        static_cast<double>(st.prompt_tokens),
        static_cast<double>(st.generated_tokens),
        static_cast<double>(st.rss_bytes) / (1024.0 * 1024.0),
    };
    jdoubleArray out = env->NewDoubleArray(7);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, 7, values);
    }
    return out;
}

JNIEXPORT void JNICALL
Java_com_mengine_LlmEngine_nativeCancel(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (eng) {
        llm_cancel(eng);
    }
}

JNIEXPORT jdoubleArray JNICALL
Java_com_mengine_LlmEngine_nativeGetStats(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    llm_stats st{};
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (eng) {
        llm_get_stats(eng, &st);
    }
    jdouble values[6] = {
        st.ttft_ms,
        st.prefill_tok_per_sec,
        st.decode_tok_per_sec,
        static_cast<double>(st.prompt_tokens),
        static_cast<double>(st.generated_tokens),
        static_cast<double>(st.rss_bytes) / (1024.0 * 1024.0),
    };
    jdoubleArray out = env->NewDoubleArray(6);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, 6, values);
    }
    return out;
}

JNIEXPORT jobjectArray JNICALL
Java_com_mengine_LlmEngine_nativeGetRuntimeInfo(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    llm_runtime_info info{};
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (eng) {
        llm_get_runtime_info(eng, &info);
    }

    jclass strCls = env->FindClass("java/lang/String");
    if (!strCls) return nullptr;
    jobjectArray out = env->NewObjectArray(6, strCls, nullptr);
    env->DeleteLocalRef(strCls);
    if (!out) return nullptr;

    char buf[64];
    auto set_i64 = [&](jsize idx, int64_t val) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(val));
        jstring s = env->NewStringUTF(buf);
        env->SetObjectArrayElement(out, idx, s);
        env->DeleteLocalRef(s);
    };

    set_i64(0, info.resolved_backend);
    set_i64(1, info.active_threads);
    set_i64(2, info.logical_cores);
    set_i64(3, info.big_cores);
    set_i64(4, static_cast<int64_t>(info.gpu_memory_bytes));
    jstring dev = env->NewStringUTF(info.device_name[0] ? info.device_name : "Unknown");
    env->SetObjectArrayElement(out, 5, dev);
    env->DeleteLocalRef(dev);
    return out;
}

JNIEXPORT void JNICALL
Java_com_mengine_LlmEngine_nativeDestroy(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* eng = reinterpret_cast<llm_engine*>(handle);
    if (eng) {
        llm_destroy(eng);
    }
}

}  // extern "C"
