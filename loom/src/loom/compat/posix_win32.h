// Minimal POSIX filesystem subset for MSVC.
//
// Supports the prefix disk store on Windows: dirent (FindFirstFileA),
// 64-bit stat/fstat, binary-safe open/read/write/pread, mkdir, atomic
// replace-rename, realtime clock, plus the pthread subset from
// pthread_win32.h. Only included on _WIN32; the POSIX path is unchanged.
#ifndef LOOM_COMPAT_POSIX_WIN32_H
#define LOOM_COMPAT_POSIX_WIN32_H
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "loom/compat/pthread_win32.h"

// Drop macros from pthread_win32.h that collide with identifiers used by the
// filesystem code (notably local variables named |read|).
#undef open
#undef read
#undef write
#undef pread

// 64-bit file offsets on Windows (UCRT off_t is 32-bit long).
#if !defined(off_t)
#define off_t int64_t
#endif

// 64-bit stat so cache files larger than 2 GiB are handled correctly. These
// macros also rewrite the |struct stat| tag to |struct _stat64|.
#define stat _stat64
#define fstat _fstat64
#define lstat _stat64

#if !defined(S_ISDIR)
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#if !defined(S_ISREG)
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif

#if !defined(_MODE_T_DEFINED)
typedef int mode_t;
#define _MODE_T_DEFINED
#endif

#if !defined(O_CLOEXEC)
#define O_CLOEXEC 0
#endif
#if !defined(O_NONBLOCK)
#define O_NONBLOCK 0
#endif
// UCRT has no O_NOFOLLOW; use a private flag bit handled by loom_win_open.
#define LOOM_WIN_O_NOFOLLOW 0x20000000
#if !defined(O_NOFOLLOW)
#define O_NOFOLLOW LOOM_WIN_O_NOFOLLOW
#endif
#if !defined(O_BINARY)
#define O_BINARY _O_BINARY
#endif

// open: forces binary mode and rejects reparse points when O_NOFOLLOW is set,
// and reports directories as EISDIR (matching POSIX open semantics).
static inline int loom_win_open(const char* path, int flags, ...) {
  int mode = 0;
  if ((flags & _O_CREAT) != 0) {
    va_list args;
    va_start(args, flags);
    mode = va_arg(args, int);
    va_end(args);
  }
  const DWORD attrs = GetFileAttributesA(path);
  if (attrs != INVALID_FILE_ATTRIBUTES) {
    if ((flags & LOOM_WIN_O_NOFOLLOW) != 0 &&
        (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
      errno = ELOOP;
      return -1;
    }
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
      errno = EISDIR;
      return -1;
    }
  }
  return _open(path, flags | _O_BINARY | _O_NOINHERIT, mode);
}
#define open loom_win_open

static inline ssize_t loom_win_write(int fd, const void* buffer,
                                     size_t count) {
  if (count > 0x7fffffffu) count = 0x7fffffffu;
  return (ssize_t)_write(fd, buffer, (unsigned int)count);
}
#define write loom_win_write

static inline ssize_t loom_win_pread64(int fd, void* buffer, size_t count,
                                       int64_t offset) {
  if (_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
  if (count > 0x7fffffffu) count = 0x7fffffffu;
  return (ssize_t)_read(fd, buffer, (unsigned int)count);
}
#define pread loom_win_pread64

static inline int loom_win_mkdir(const char* path, int mode) {
  (void)mode;
  return _mkdir(path);
}
#define mkdir loom_win_mkdir
#define rmdir _rmdir

// rename: replace destination atomically on the same volume, write-through.
static inline int loom_win_rename(const char* old_path,
                                  const char* new_path) {
  if (MoveFileExA(old_path, new_path,
                  MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    return 0;
  }
  switch (GetLastError()) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
      errno = ENOENT;
      break;
    case ERROR_ACCESS_DENIED:
      errno = EACCES;
      break;
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS:
      errno = EEXIST;
      break;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
      errno = ENOMEM;
      break;
    default:
      errno = EIO;
      break;
  }
  return -1;
}
#define rename loom_win_rename

#if !defined(CLOCK_REALTIME)
#define CLOCK_REALTIME 0
#endif
static inline int loom_win_clock_gettime(int clock_id,
                                         struct timespec* out) {
  (void)clock_id;
  return timespec_get(out, TIME_UTC) == TIME_UTC ? 0 : -1;
}
#define clock_gettime loom_win_clock_gettime

// Minimal dirent layer over FindFirstFileA/FindNextFileA.
struct dirent {
  char d_name[MAX_PATH];
};

typedef struct loom_win_dir_t {
  HANDLE handle;
  WIN32_FIND_DATAA find_data;
  struct dirent entry;
  int first;
} DIR;

static inline DIR* opendir(const char* path) {
  if (!path || path[0] == '\0') {
    errno = EINVAL;
    return NULL;
  }
  const size_t length = strlen(path);
  char* pattern = (char*)malloc(length + 3);
  if (!pattern) {
    errno = ENOMEM;
    return NULL;
  }
  memcpy(pattern, path, length);
  size_t cursor = length;
  if (pattern[cursor - 1] != '\\' && pattern[cursor - 1] != '/') {
    pattern[cursor++] = '\\';
  }
  pattern[cursor++] = '*';
  pattern[cursor] = '\0';

  WIN32_FIND_DATAA find_data;
  HANDLE handle = FindFirstFileA(pattern, &find_data);
  free(pattern);
  if (handle == INVALID_HANDLE_VALUE) {
    const DWORD error = GetLastError();
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
      errno = ENOENT;
    } else if (error == ERROR_ACCESS_DENIED) {
      errno = EACCES;
    } else {
      errno = EIO;
    }
    return NULL;
  }
  DIR* dir = (DIR*)calloc(1, sizeof(DIR));
  if (!dir) {
    FindClose(handle);
    errno = ENOMEM;
    return NULL;
  }
  dir->handle = handle;
  dir->find_data = find_data;
  dir->first = 1;
  dir->entry.d_name[0] = '\0';
  return dir;
}

static inline struct dirent* readdir(DIR* dir) {
  if (!dir) return NULL;
  if (dir->first) {
    dir->first = 0;
  } else if (!FindNextFileA(dir->handle, &dir->find_data)) {
    return NULL;
  }
  strncpy(dir->entry.d_name, dir->find_data.cFileName,
          sizeof(dir->entry.d_name) - 1);
  dir->entry.d_name[sizeof(dir->entry.d_name) - 1] = '\0';
  return &dir->entry;
}

static inline int closedir(DIR* dir) {
  if (!dir) {
    errno = EINVAL;
    return -1;
  }
  if (dir->handle != INVALID_HANDLE_VALUE) {
    FindClose(dir->handle);
  }
  free(dir);
  return 0;
}

#endif  // defined(_WIN32)
#endif  // LOOM_COMPAT_POSIX_WIN32_H
