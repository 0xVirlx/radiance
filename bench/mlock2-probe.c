/* mlock2-probe.c -- what RLIMIT_MEMLOCK charges for an MLOCK_ONFAULT range.
 *
 * Backs the claim in docs/IMPLEMENTATION.md ("The pinned host pool, RLIMIT_MEMLOCK, and the one
 * stall nobody measured") that do_mlock charges the whole requested length against the limit
 * before it looks at MLOCK_ONFAULT, so mlock2 is a budget for the range and not for the pages
 * faulted in, and that a refused call locks nothing.
 *
 *   cc -O2 -o /tmp/mlock2-probe bench/mlock2-probe.c && /tmp/mlock2-probe
 *
 * On a session whose hard limit is 8 MiB: 4 and 8 MiB pass with VmLck set, 9 MiB and up return
 * ENOMEM with VmLck 0. No card, no container, nothing to clean up.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>

int main(void) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 1;
    printf("RLIMIT_MEMLOCK soft=%lld hard=%lld\n", (long long)rl.rlim_cur, (long long)rl.rlim_max);

    const size_t sizes[] = {4u << 20, 8u << 20, 9u << 20, 64u << 20, 256u << 20};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        const size_t n = sizes[i];
        void* p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap"); return 1; }
        const int rc = mlock2(p, n, MLOCK_ONFAULT);
        const int e = errno;

        char line[256] = {0};
        FILE* f = fopen("/proc/self/status", "r");
        while (f && fgets(line, sizeof line, f))
            if (!strncmp(line, "VmLck:", 6)) break;
        if (f) fclose(f);

        printf("mlock2(MLOCK_ONFAULT) %8zu -> %s errno=%s | %s", n, rc == 0 ? "ok" : "FAIL",
               rc == 0 ? "-" : strerror(e), line);
        munmap(p, n);
    }
    return 0;
}
