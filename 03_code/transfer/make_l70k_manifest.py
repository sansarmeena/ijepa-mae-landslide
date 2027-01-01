"""Manifest (path, size, CRC32 from the zip directory) of the CAS and LMHLD test images and labels in Landslide70K.zip.

Input: the 7-Zip -slt listing l70k_full_listing.txt. Output: L70K_TEST_CAS_LMHLD_MANIFEST.tsv, and its MD5 printed.
"""
import hashlib

B = chr(92)
rows, cur = [], {}
for line in open("l70k_full_listing.txt", encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    if line.startswith("Path = "):
        if cur:
            rows.append(cur)
        cur = {"p": line[7:]}
    elif cur and line.startswith("Size = "):
        cur["s"] = line[7:]
    elif cur and line.startswith("CRC = "):
        cur["c"] = line[6:]
if cur:
    rows.append(cur)

keep = []
for r in rows:
    parts = r["p"].split(B)
    if len(parts) == 6 and parts[0] == "Landslide70K" and parts[1] in ("CAS", "LMHLD") \
            and parts[3] == "test" and parts[4] in ("images", "labels") and r.get("c"):
        keep.append(r)
txt = "".join(f'{r["p"].replace(B, "/")}\t{r["s"]}\t{r["c"]}\n' for r in sorted(keep, key=lambda r: r["p"]))
open("L70K_TEST_CAS_LMHLD_MANIFEST.tsv", "w", encoding="utf-8", newline="\n").write(txt)
imgs = [r for r in keep if r["p"].split(B)[4] == "images"]
print("entries", len(keep), "images", len(imgs), "md5", hashlib.md5(txt.encode()).hexdigest())
for ds in ("CAS", "LMHLD"):
    print(ds, sum(1 for r in imgs if r["p"].split(B)[1] == ds))
print("ydl_32", sum(1 for r in imgs if r["p"].split(B)[2] == "ydl_32"))
