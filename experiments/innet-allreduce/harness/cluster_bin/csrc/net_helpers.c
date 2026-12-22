#include <sys/socket.h>
#include <netinet/in.h>
#include <stdint.h>

// Best-effort socket buffer sizing. Tries requested size, then halves down to 256 KiB
// if the OS caps SO_RCVBUF / SO_SNDBUF (e.g., Linux net.core.rmem_max).
int cluster_set_sock_bufs(int fd, int rcv_bytes, int snd_bytes) {
    int r = rcv_bytes;
    while (r >= 262144) {
        if (setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &r, sizeof(r)) == 0) {
            break;
        }
        r /= 2;
    }
    int s = snd_bytes;
    while (s >= 262144) {
        if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &s, sizeof(s)) == 0) {
            break;
        }
        s /= 2;
    }
    int actual_r = 0;
    socklen_t len = sizeof(actual_r);
    if (getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &actual_r, &len) == 0) {
        return actual_r;
    }
    return 0;
}
