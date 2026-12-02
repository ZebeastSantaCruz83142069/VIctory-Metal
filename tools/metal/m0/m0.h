/* M0 probe mailbox, shared by the PE side (m0probe.exe) and the Mac side (m0metal.dylib)
 * inside one Wine process. The PE side fills a request and bumps req; the Mac side
 * answers and sets ack = req. No call crosses the Win64/SysV boundary. */
#include <stdint.h>
#define M0_TOKEN 0x5649435430304d30ull /* "VICT00M0" */
enum { M0_PING = 0, M0_MAKE = 1, M0_RUN = 2, M0_FREE = 3 };
struct m0_box {
    uint64_t token;
    volatile uint32_t req, ack;
    uint32_t op, id;     /* id: buffer slot for RUN/FREE, returned by MAKE */
    uint64_t addr, len;  /* MAKE: memory to wrap; RUN: bytes to process (0 = whole buffer) */
    uint32_t seed;
    int32_t result;      /* 0 ok, <0 failed (msg says why) */
    uint64_t ns;         /* Mac-side time of the operation */
    uint64_t bad;        /* RUN: words the GPU saw that differed from the CPU pattern */
    char msg[192];
};
/* Pattern the CPU writes before a RUN; the GPU checks it and writes back f(e) = e*3+1. */
static inline uint32_t m0_pattern(uint32_t i, uint32_t seed) { return (i * 2654435761u) ^ seed; }
