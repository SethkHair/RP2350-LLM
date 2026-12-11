#include "ff.h"

DWORD get_fattime(void) {
    /* 2024-01-01 00:00:00 fixed timestamp (read-only model loads) */
    return ((DWORD)(2024 - 1980) << 25) | ((DWORD)1 << 21) | ((DWORD)1 << 16);
}
