"""Made-up count files through summarise_ext.main(): the good case, then one broken file at a time. Needs numpy only."""
import contextlib, io, json, os, shutil, sys, tarfile, tempfile
import numpy as np
import summarise_ext as S
S.EXPECT = {"gdcld": 40, "l70k_ood": 20}
root = tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)
K = {"gdcld": np.array([f"g{i:03d}" for i in range(40)]), "l70k": np.array([f"l{i:03d}" for i in range(26)])}
GT = {d: rng.integers(100, 900, len(k)) for d, k in K.items()}


def counts(d, hit, n):                           # hit = share of landslide pixels found
    g = GT[d][:, None].repeat(n, 1); tp = (g * np.clip(hit + np.linspace(-.02, .02, n), 0, 1)).astype(np.int64); fp = np.full_like(g, 50)
    return np.stack([tp, fp, g - tp, 1000 - g - fp], -1)


def write(base, e, hit, n, ref=None):
    os.makedirs(f"{base}/{e}"); json.dump([{"seed": s} for s in range(n)], open(f"{base}/{e}/decoders.json", "w"))
    for d, k in K.items():
        c = counts(d, hit, n)
        if ref is not None: c[:, :3] = ref[d]
        for r in (0, 1): np.savez(f"{base}/{e}/{d}_rank{r}.npz", keys=k[r::2], counts=c[r::2], world=2)


def setup():
    for x in os.listdir(root): shutil.rmtree(f"{root}/{x}")
    ref = {d: counts(d, .2, 3) for d in K}
    write(f"{root}/old", S.REF, .2, 3); write(f"{root}/new", S.REF, .2, 5, ref)
    write(f"{root}/new", S.NEW[0], .5, 5); write(f"{root}/new", S.NEW[1], .2, 5)
    os.makedirs(f"{root}/tar")
    with tarfile.open(f"{root}/tar/a.tar", "w") as t:
        for i, k in enumerate(K["l70k"]):
            b = json.dumps({"dataset": "LMHLD", "site": "ydl_32" if i < 6 else "x"}).encode(); q = tarfile.TarInfo(f"{k}.json"); q.size = len(b); t.addfile(q, io.BytesIO(b))
    for e in [S.REF, *S.NEW]:
        os.makedirs(f"{root}/res/{e}")
        for s in S.SEEDS: json.dump({"seed": s, "final_epoch": 20, "ckpt": e, "test_final": {"iou": .4}}, open(f"{root}/res/{e}/p100_s{s}.json", "w"))


def run(*extra):
    sys.argv = ["x", "--counts", f"{root}/new", "--ref_counts", f"{root}/old", "--out", f"{root}/out", "--probe_results", f"{root}/res",
                "--probe_archive", f"{root}/res", "--l70k_dir", f"{root}/tar", *extra]
    with contextlib.redirect_stdout(io.StringIO()): S.main()
    return json.load(open(f"{root}/out/result.json"))["decision"] if "--check6" not in extra else None


def edit(p, fn):
    z = dict(np.load(p)); fn(z); np.savez(p, **z)


def edit_json(p, **kw):
    r = json.load(open(p)); r.update(kw); json.dump(r, open(p, "w"))


D = f"{root}/new/{S.NEW[0]}"
def swap_key(z): z["keys"] = z["keys"].copy(); z["keys"][0] = "zzz"
def dup_key(z): z["keys"] = z["keys"].copy(); z["keys"][0] = z["keys"][1]
def label(z): z["counts"][0, 0, 2] += 1; z["counts"][0, 0, 3] -= 1
def extra(z): z["counts"] = np.concatenate([z["counts"], z["counts"][:1]])
def refshift(z): z["counts"][0, 0, 1] += 1; z["counts"][0, 0, 3] -= 1
bad = {"missing rank": lambda: os.remove(f"{D}/gdcld_rank1.npz"), "substituted patch": lambda: edit(f"{D}/gdcld_rank0.npz", swap_key),
       "duplicate patch": lambda: edit(f"{D}/l70k_rank0.npz", dup_key), "changed label": lambda: edit(f"{D}/l70k_rank0.npz", label),
       "reference not reproduced": lambda: edit(f"{root}/new/{S.REF}/gdcld_rank0.npz", refshift),
       "wrong seeds": lambda: json.dump([{"seed": s} for s in (0, 1, 2, 3, 3)], open(f"{D}/decoders.json", "w")),
       "unfinished probe": lambda: edit_json(f"{root}/res/{S.NEW[0]}/p100_s2.json", final_epoch=12),
       "extra count row": lambda: edit(f"{D}/gdcld_rank0.npz", extra),
       "in-region NaN": lambda: edit_json(f"{root}/res/{S.NEW[0]}/p100_s1.json", test_final={"iou": float("nan")}),
       "in-region infinite": lambda: edit_json(f"{root}/res/{S.NEW[0]}/p100_s1.json", test_final={"iou": float("inf")}),
       "in-region too low": lambda: [edit_json(f"{root}/res/{S.NEW[1]}/p100_s{s}.json", test_final={"iou": .3}) for s in S.SEEDS]}
try:
    setup(); r = run(); assert r["outcome"] == 1 and r["winner"] == S.NEW[0], r; run("--check6")
    for name, f in bad.items():
        setup(); f()
        try: run()
        except SystemExit: continue
        raise AssertionError(f"accepted: {name}")
    setup()
    try: run("--no_verdict", f"{S.NEW[1]}=x"); raise AssertionError("a complete encoder was left out")
    except SystemExit: pass
    shutil.rmtree(f"{root}/res/{S.NEW[1]}"); assert run("--no_verdict", f"{S.NEW[1]}=dropped")["tested"] == [S.NEW[0]]
    print("count files: good case, dropped case and", len(bad) + 1, "broken cases behave as expected")
finally:
    shutil.rmtree(root)
