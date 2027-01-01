import hashlib, difflib, shutil, os, stat, datetime
P="TEST_PLAN_FROZEN_DINOV3_EODINO.md"; D="council/step1_plan/05_test_plan_draft2.md"
raw=open(P,"rb").read()
assert hashlib.md5(raw).hexdigest()=="e4d3e1544d07dd09e7778ff1671ceb9f"
open(D,"wb").write(raw)
now=datetime.datetime.now().astimezone().isoformat(timespec="seconds")
lines=raw.decode("utf-8").split("\n")
i=[k for k,l in enumerate(lines) if l.startswith("**Status:**")]; assert len(i)==1
eol="\r" if lines[i[0]].endswith("\r") else ""
lines[i[0]]=("**Status:** FROZEN, version 1.0, 16 December 2026, approved by the author. Same content as draft 2, which was revised after a review by GPT-6.3-Astra, Gemini 4 Neon and Grok 4.7 (section 13). At the freeze nothing had been downloaded, coded or run, and no result existed. Checksum and time: `FREEZE_RECORD.md`. Any later change goes in a separate dated amendment file, not here."+eol)
new="\n".join(lines).encode("utf-8"); open(P,"wb").write(new)
d=[l for l in difflib.unified_diff(raw.decode().splitlines(),new.decode().splitlines(),lineterm="",n=0) if l[:1] in "+-" and l[:3] not in("+++","---")]
assert len(d)==2, d
m,s=hashlib.md5(new).hexdigest(),hashlib.sha256(new).hexdigest()
open("FREEZE_RECORD.md","w",encoding="utf-8",newline="\n").write(f"""# Freeze record

- File: `{P}`, version 1.0
- Frozen: {now}, on the author's approval in chat ("Yes, freeze it")
- MD5: `{m}`
- SHA-256: `{s}`
- Size: {len(new)} bytes
- Difference from draft 2 (MD5 e4d3e1544d07dd09e7778ff1671ceb9f, kept as `{D}`): the status line only
- State at the freeze: no model downloaded, no code written, no run started, no new-encoder score

The time comes from this PC's clock. It is a record, not independent proof of the date.

## Amendments

None.
""")
for f in (P,D): os.chmod(f,stat.S_IREAD)
print(now,m,s,len(new))
