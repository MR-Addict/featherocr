/* Measure a fresh CLI process, including startup, output, and teardown. */
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double milliseconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return 1000.0 * now.tv_sec + now.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        double start = milliseconds();
        pid_t pid = fork();
        if (pid < 0) return 1;
        if (!pid) {
            execl("./featherocr", "featherocr", argv[i], "--json", (char *)NULL);
            _exit(9);
        }
        int status;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
            (WEXITSTATUS(status) != 0 && WEXITSTATUS(status) != 4)) return 2;
        printf("%s %.4f\n", argv[i], milliseconds() - start);
        fflush(stdout);
        usleep(30000);
    }
    return 0;
}
