#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/usbdevice_fs.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

struct event {
    int64_t when_ns;
    const char *name;
    int fd;
    uintptr_t urb_pointer;
    int urb_type;
    int endpoint;
    int requested_length;
    int actual_length;
    int urb_status;
    int iiod_iq_reply_bytes;
    char iiod_command[96];
    int iiod_zero_reply;
};

static int log_fd = -1;
static _Atomic int log_failures;
static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static int (*next_ioctl)(int, unsigned long, ...);

static void resolve_ioctl(void)
{
    next_ioctl = dlsym(RTLD_NEXT, "ioctl");
    if (next_ioctl == NULL)
        atomic_fetch_add(&log_failures, 1);
}

static int64_t monotonic_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        atomic_fetch_add(&log_failures, 1);
        return -1;
    }
    return (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
}

static void append(const char *data, size_t size)
{
    ssize_t count;
    do {
        count = write(log_fd, data, size);
    } while (count < 0 && errno == EINTR);
    if (count < 0 || (size_t)count != size)
        atomic_fetch_add(&log_failures, 1);
}

static void log_event(struct event event, int result, int error)
{
    char dev_path[128] = "-";
    if (event.fd >= 0) {
        char fd_path[40];
        snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", event.fd);
        ssize_t length = readlink(fd_path, dev_path, sizeof(dev_path) - 1);
        if (length < 0 || (size_t)length == sizeof(dev_path) - 1) {
            atomic_fetch_add(&log_failures, 1);
            dev_path[0] = '?';
            dev_path[1] = '\0';
        } else {
            dev_path[length] = '\0';
        }
    }
    char row[512];
    int size = snprintf(row, sizeof(row),
                        "%" PRId64 "\t%s\t%d\t%ld\t%d\t%s\t%" PRIxPTR
                        "\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%d\n",
                        event.when_ns, event.name, getpid(), syscall(SYS_gettid),
                        event.fd, dev_path, event.urb_pointer, event.urb_type,
                        event.endpoint, event.requested_length, event.actual_length,
                        event.urb_status, result, error, event.iiod_iq_reply_bytes,
                        event.iiod_command[0] ? event.iiod_command : "-", event.iiod_zero_reply);
    if (size < 0 || (size_t)size >= sizeof(row)) {
        atomic_fetch_add(&log_failures, 1);
        return;
    }
    append(row, (size_t)size);
}

static struct event marker(const char *name)
{
    return (struct event){.when_ns = monotonic_ns(), .name = name, .fd = -1,
                          .urb_type = -1, .endpoint = -1};
}

__attribute__((constructor)) static void begin(void)
{
    const char *path = getenv("SPF_USB_AUDIT_LOG");
    if (path == NULL)
        return;
    log_fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0600);
    if (log_fd < 0)
        return;
    const char header[] = "monotonic_ns\tevent\tpid\ttid\tfd\tusbfs_path\turb_pointer\t"
                          "urb_type\tendpoint\trequested_length\tactual_length\turb_status\tresult\terrno\t"
                          "iiod_iq_reply_bytes\tiiod_command\tiiod_zero_reply\n";
    append(header, sizeof(header) - 1);
    log_event(marker("start"), 0, 0);
}

__attribute__((destructor)) static void end(void)
{
    if (log_fd >= 0) {
        struct event finished = marker("end");
        log_event(finished, atomic_load(&log_failures), 0);
        close(log_fd);
    }
}

/* Only recognize complete, short iiOD OUT command lines. No IQ bytes are logged. */
static void snapshot_command(struct event *event, const struct usbdevfs_urb *urb)
{
    const char *payload = urb->buffer;
    int len = urb->buffer_length;
    char line[sizeof(event->iiod_command)];

    if (payload == NULL || len < 3 || len > (int)sizeof(line) ||
        payload[len - 2] != '\r' || payload[len - 1] != '\n')
        return;
    len -= 2;
    for (int i = 0; i < len; i++) {
        char ch = payload[i];
        if ((ch < 'a' || ch > 'z') && (ch < 'A' || ch > 'Z') &&
            (ch < '0' || ch > '9') && ch != ' ' && ch != '_' && ch != ':' && ch != '-')
            return;
    }
    memcpy(line, payload, len);
    line[len] = '\0';
    const char *device = strstr(line, " iio:device");
    if (device == NULL)
        return;
    if (strncmp(line, "OPEN ", 5) == 0 || strncmp(line, "READBUF ", 8) == 0 ||
        strncmp(line, "CLOSE ", 6) == 0 ||
        (strncmp(line, "READ ", 5) == 0 && strstr(device, " BUFFER data_available")))
        memcpy(event->iiod_command, line, len + 1);
}

static void snapshot_reply(struct event *event, const struct usbdevfs_urb *urb)
{
    const char *payload = urb->buffer;
    if (event->urb_status != 0 || event->urb_type != USBDEVFS_URB_TYPE_BULK ||
        !(event->endpoint & 0x80) || event->requested_length != 1024 || payload == NULL)
        return;
    if (event->actual_length == 8 && memcmp(payload, "4194304\n", 8) == 0)
        event->iiod_iq_reply_bytes = 4194304;
    if (event->actual_length == 2 && memcmp(payload, "0\n", 2) == 0)
        event->iiod_zero_reply = 1;
}

static void snapshot_urb(struct event *event, const struct usbdevfs_urb *urb)
{
    event->urb_pointer = (uintptr_t)urb;
    event->urb_type = urb->type;
    event->endpoint = urb->endpoint;
    event->requested_length = urb->buffer_length;
    if (urb->type == USBDEVFS_URB_TYPE_CONTROL && urb->buffer != NULL && urb->buffer_length >= 8)
        event->endpoint |= *(const unsigned char *)urb->buffer & 0x80;
    if (urb->type == USBDEVFS_URB_TYPE_BULK && !(event->endpoint & 0x80))
        snapshot_command(event, urb);
}

/* The ioctl ABI passes an optional third machine word (x2 on this Pi).
 * Keep that word intact for requests with pointer, scalar, or unused arguments. */
int observe_ioctl(int fd, unsigned long request, uintptr_t argument) __asm__("ioctl");

int observe_ioctl(int fd, unsigned long request, uintptr_t argument)
{
    const int incoming_errno = errno;
    pthread_once(&resolve_once, resolve_ioctl);
    struct event event = {.fd = fd, .urb_type = -1, .endpoint = -1};
    if (log_fd >= 0) {
        switch (request) {
        case USBDEVFS_SUBMITURB:
            event.name = "submit";
            event.when_ns = monotonic_ns();
            snapshot_urb(&event, (const struct usbdevfs_urb *)argument);
            break;
        case USBDEVFS_REAPURB:
            event.name = "reap";
            break;
        case USBDEVFS_REAPURBNDELAY:
            event.name = "reap_ndelay";
            break;
        case USBDEVFS_DISCARDURB:
            event.name = "discard";
            event.urb_pointer = argument;
            break;
        case USBDEVFS_CONTROL: {
            const struct usbdevfs_ctrltransfer *transfer = (const void *)argument;
            event.name = "control";
            event.urb_type = USBDEVFS_URB_TYPE_CONTROL;
            event.endpoint = transfer->bRequestType & 0x80;
            event.requested_length = transfer->wLength;
            break;
        }
        case USBDEVFS_BULK: {
            const struct usbdevfs_bulktransfer *transfer = (const void *)argument;
            event.name = "bulk";
            event.urb_type = USBDEVFS_URB_TYPE_BULK;
            event.endpoint = transfer->ep;
            event.requested_length = transfer->len;
            break;
        }
        }
    }
    errno = incoming_errno;
    int result = next_ioctl != NULL ? next_ioctl(fd, request, argument) : syscall(SYS_ioctl, fd, request, argument);
    const int saved_errno = errno;
    if (event.name != NULL) {
        if (request == USBDEVFS_REAPURB || request == USBDEVFS_REAPURBNDELAY) {
            if (result == 0) {
                const struct usbdevfs_urb *urb = *(struct usbdevfs_urb **)argument;
                snapshot_urb(&event, urb);
                event.actual_length = urb->actual_length;
                event.urb_status = urb->status;
                snapshot_reply(&event, urb);
            } else if (saved_errno == EAGAIN) {
                return result;
            }
        } else if ((request == USBDEVFS_CONTROL || request == USBDEVFS_BULK) && result >= 0) {
            event.actual_length = result;
        }
        if (event.when_ns == 0)
            event.when_ns = monotonic_ns();
        log_event(event, result, result < 0 ? saved_errno : 0);
    }
    errno = saved_errno;
    return result;
}
