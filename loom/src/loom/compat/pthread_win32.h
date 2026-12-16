// Minimal pthread/POSIX subset for MSVC.
// Compile-only support for the Ciru 0004-0007 patch series on Windows:
// the NPU offload path defaults to off (LOOM_NPU_OFFLOAD=off) and is not
// exercised here, so these wrappers only need to compile and to behave
// correctly if the mutex/cond pair is ever used.
#ifndef LOOM_COMPAT_PTHREAD_WIN32_H
#define LOOM_COMPAT_PTHREAD_WIN32_H
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#include <io.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef HANDLE pthread_t;
typedef CRITICAL_SECTION pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;

static inline int pthread_mutex_init(pthread_mutex_t* m, const void* a) { (void)a; InitializeCriticalSection(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t* m) { DeleteCriticalSection(m); return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t* m) { EnterCriticalSection(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t* m) { LeaveCriticalSection(m); return 0; }

static inline int pthread_cond_init(pthread_cond_t* c, const void* a) { (void)a; InitializeConditionVariable(c); return 0; }
static inline int pthread_cond_destroy(pthread_cond_t* c) { (void)c; return 0; }
static inline int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) { return SleepConditionVariableCS(c, m, INFINITE) ? 0 : -1; }
static inline int pthread_cond_signal(pthread_cond_t* c) { WakeConditionVariable(c); return 0; }
static inline int pthread_cond_broadcast(pthread_cond_t* c) { WakeAllConditionVariable(c); return 0; }

typedef struct loom_pthread_trampoline_t { void* (*fn)(void*); void* arg; } loom_pthread_trampoline_t;
static unsigned __stdcall loom_pthread_trampoline(void* p) {
  loom_pthread_trampoline_t t = *(loom_pthread_trampoline_t*)p;
  free(p);
  t.fn(t.arg);
  return 0;
}
static inline int pthread_create(pthread_t* th, const void* attr, void* (*fn)(void*), void* arg) {
  (void)attr;
  loom_pthread_trampoline_t* t = (loom_pthread_trampoline_t*)malloc(sizeof(*t));
  if (!t) return -1;
  t->fn = fn; t->arg = arg;
  uintptr_t h = _beginthreadex(NULL, 0, loom_pthread_trampoline, t, 0, NULL);
  if (!h) { free(t); return -1; }
  *th = (HANDLE)h;
  return 0;
}
static inline int pthread_join(pthread_t th, void** ret) { (void)ret; WaitForSingleObject(th, INFINITE); CloseHandle(th); return 0; }
static inline pthread_t pthread_self(void) { return GetCurrentThread(); }

typedef struct { unsigned long long bits[16]; } cpu_set_t;
#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
#endif
#define CPU_ZERO(s) memset((s), 0, sizeof(*(s)))
#define CPU_SET(c, s) ((s)->bits[(c) / 64] |= (1ULL << ((c) % 64)))
#define CPU_ISSET(c, s) (((s)->bits[(c) / 64] >> ((c) % 64)) & 1ULL)
static inline int pthread_setaffinity_np(pthread_t th, size_t sz, const cpu_set_t* s) {
  (void)sz;
  unsigned i = 0;
  while (i < 1024 && !CPU_ISSET(i, s)) i++;
  if (i >= 1024) return 0;
  SetThreadAffinityMask(th, (DWORD_PTR)(1ULL << (i % 64)));
  return 0;
}
#define pthread_setname_np(...) ((void)0)

#ifndef _SSIZE_T_DEFINED
typedef long long ssize_t;
#define _SSIZE_T_DEFINED
#endif
#define close _close
#define open _open
#define read _read
#define write _write
#define unlink _unlink
#define getpid _getpid
static inline int loom_win_nanosleep(const struct timespec* req) {
  Sleep((DWORD)(req->tv_sec * 1000LL + req->tv_nsec / 1000000LL));
  return 0;
}
#define nanosleep(req, rem) loom_win_nanosleep(req)
static inline long loom_win_pread(int fd, void* buf, unsigned count, long long off) {
  if (_lseeki64(fd, off, SEEK_SET) < 0) return -1;
  return _read(fd, buf, count);
}
#define pread loom_win_pread
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#ifndef R_OK
#define R_OK 4
#endif
static inline int loom_win_posix_memalign(void** out, size_t align, size_t size) {
  if (align <= 16) { *out = malloc(size); return *out ? 0 : 12; }
  *out = _aligned_malloc(size, align);
  return *out ? 0 : 12;
}
#define posix_memalign(out, align, size) loom_win_posix_memalign((out), (align), (size))
#endif
#endif