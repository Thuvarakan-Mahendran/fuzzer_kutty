/*
 * fuzz_range_begin.c – first object of every QEMU-mode target.
 *
 * The linker lays out .text in command-line order: the C runtime start files,
 * then this file, the target and harness sources, fuzz_range_end.c, and only
 * then the statically linked C library. The two marker functions therefore
 * bracket exactly the target's code. The build writes their addresses to
 * <binary>.coderange, and run_campaign.sh passes them to AFL++ as
 * AFL_CODE_START / AFL_CODE_END so that QEMU mode instruments only the target
 * (as compiler instrumentation does for native builds) instead of counting
 * libc and start-up edges as coverage.
 *
 * Requires -fno-reorder-functions (no .text.startup/.text.hot/.text.unlikely
 * subsections, which the linker would group outside the bracket).
 */
__attribute__((used, noinline)) void __fuzz_target_code_begin(void) { }
