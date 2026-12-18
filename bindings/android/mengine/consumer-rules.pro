# Keep MEngine JNI entrypoints and callback interface intact under R8 / ProGuard
-keep class com.mengine.LlmEngine {
    native <methods>;
}
-keep interface com.mengine.LlmEngine$TokenListener {
    boolean onTokenBytes(byte[]);
}
-keepclassmembers class * implements com.mengine.LlmEngine$TokenListener {
    public boolean onTokenBytes(byte[]);
}
-keep interface com.mengine.LlmEngine$BenchmarkListener {
    boolean onProgress(int, int, int, double);
}
-keepclassmembers class * implements com.mengine.LlmEngine$BenchmarkListener {
    public boolean onProgress(int, int, int, double);
}
