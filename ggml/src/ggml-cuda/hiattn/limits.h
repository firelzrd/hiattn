// How much of VRAM, RAM and SSD indexed attention may use: plain C++, for ladder.h.
//
// Without a limit only the space that is really free counts, whoever uses the rest. A limit is for what indexed attention
// itself holds, so that a test gives the same result whatever else runs on the machine:
//   free = min(really free, limit - held)
// HIATTN_VRAM_MAX, HIATTN_RAM_MAX, HIATTN_SSD_MAX: these limits in MiB (VRAM: per GPU); 0 for RAM or SSD: not used at all
// HIATTN_SSD_DIR: where the file for the SSD goes; without it nothing is ever written there
// HIATTN_SSD_WRITES: MiB that may be written to the SSD in all, while the program runs
// HIATTN_KEEP_FREE: MiB of VRAM and of RAM to leave free
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if !defined(_WIN32)
#include <sys/statvfs.h>
#endif

namespace ha_ladder {

struct limits {
    double most[3] = {1e30, 1e30, 0};       // VRAM, RAM, SSD in bytes
    double ssd_writes = 1e30;
    double keep_free = 512.0 * 1048576;
    const char * ssd_dir = nullptr;

    static limits from_env() {
        const auto mib = [](const char * name, double otherwise) {
            const char * e = getenv(name);
            return e && *e ? std::max(0.0, atof(e)) * 1048576 : otherwise;
        };
        limits L;
        L.ssd_dir = getenv("HIATTN_SSD_DIR");
        if (L.ssd_dir && !*L.ssd_dir) L.ssd_dir = nullptr;
        L.most[0] = mib("HIATTN_VRAM_MAX", 1e30);
        L.most[1] = mib("HIATTN_RAM_MAX", 1e30);
        L.most[2] = L.ssd_dir ? mib("HIATTN_SSD_MAX", 1e30) : 0;
        L.ssd_writes = mib("HIATTN_SSD_WRITES", 1e30);
        L.keep_free = mib("HIATTN_KEEP_FREE", L.keep_free);
        return L;
    }

    // what the system can still give, 0 if unknown: an unknown store is not filled
    static double ram_free() {
        double kib = 0;
        if (FILE * f = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), f)) if (sscanf(line, "MemAvailable: %lf", &kib) == 1) break;
            fclose(f);
        }
        return kib * 1024;
    }
    double ssd_free() const {
#if !defined(_WIN32)
        struct statvfs s;
        if (ssd_dir && statvfs(ssd_dir, &s) == 0) return (double) s.f_bavail * s.f_frsize;
#endif
        return 0;
    }

    // cap and other of ladder::plan: held[k] is what the ladder has in store k, really_free[k] what the system has left
    void stores(const double held[3], const double really_free[3], double cap[3], double other[3]) const {
        for (int k = 0; k < 3; k++) {
            const double room = std::min(std::max(0.0, really_free[k]), most[k] - held[k]);
            cap[k] = std::max(0.0, held[k] + room);
            other[k] = cap[k] - held[k] - room;             // above 0 when more is held than the limit allows
        }
    }
};

} // namespace ha_ladder
