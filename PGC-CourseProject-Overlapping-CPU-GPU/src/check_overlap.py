import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
total, count, hit = db.execute("""
    SELECT COUNT(*), SUM(m.end - m.start),
           SUM(EXISTS(SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL k
                      WHERE k.start < m.end AND k.end > m.start))
    FROM CUPTI_ACTIVITY_KIND_MEMCPY m WHERE m.copyKind = 1
""").fetchone()[0:3]
copies, copy_ns, overlapping = total, count, hit

# Merge kernel intervals so shared time is not counted twice.
kernels = []
for s, e in db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"):
    if kernels and s <= kernels[-1][1]:
        kernels[-1][1] = max(kernels[-1][1], e)
    else:
        kernels.append([s, e])

shared = 0
for s, e in db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 1"):
    shared += sum(max(0, min(e, ke) - max(s, ks)) for ks, ke in kernels)

print(f"Uploads overlapping a kernel: {overlapping} / {copies}")
print(f"Overlap: {shared / 1e6:.3f} ms of {copy_ns / 1e6:.3f} ms upload time "
      f"({100 * shared / copy_ns:.1f}%)")
