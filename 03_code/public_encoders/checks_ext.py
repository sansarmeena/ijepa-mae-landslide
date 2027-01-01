#!/usr/bin/env python3
"""Section 8 checks. No transfer score of a new encoder is computed or printed here.
  features   checks 2-4, one GPU: each encoder against its reference implementation, token order, frozen state
  reproduce  check 1: mae_eff304k seeds 0-2 through eval_transfer_ext.py equal the saved counts, pixel for pixel
  readable   check 5: every patch of both transfer sets decodes (counted, not scored)
  scorer     after the runs: eval_transfer_ext.py gives the same in-region counts as the probe's own test
"""
import argparse, glob, json, math, os, sys
HERE, T = os.path.dirname(os.path.abspath(__file__)), "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path[:0] = [HERE, T]
import numpy as np, torch
import ext_encoders as EX
W, REF, TOL = EX.W, "mae_eff304k", 1e-3          # TOL: largest relative L2 error of any token


def ten_patches():
    import eval_perpatch_v3 as EP                # in-region VALIDATION images; labels unused
    out = []
    for p in sorted(glob.glob(f"{T}/probe_data_v3/p100/val/*.tar")):
        for _, parts in EP.read_tar(p):
            img = EP.decode(parts)[0]
            if img.std() > 10:
                out.append(img)
            if len(out) == 10:
                return np.stack(out)


def rel(a, b):                                   # (B, C, H, W) maps, error per token
    a, b = a.float(), b.float()
    return float(((a - b).norm(dim=1) / b.norm(dim=1)).max())


def picture(name, img, f):
    """Check 4 by eye: image beside the first three principal components of its last-block features."""
    from PIL import Image
    os.makedirs(f"{W}/check4", exist_ok=True); rows = []
    for i in (0, 3, 6, 9):
        t = f[i].float().flatten(1).T; t = t - t.mean(0); p = (t @ torch.linalg.svd(t, full_matrices=False)[2][:3].T).reshape(32, 32, 3)
        p = ((p - p.amin((0, 1))) / (p.amax((0, 1)) - p.amin((0, 1))) * 255).byte().cpu().numpy()
        rows.append(np.hstack([img[i], np.asarray(Image.fromarray(p).resize((512, 512), 0))]))
    Image.fromarray(np.vstack(rows)).resize((768, 1536)).save(f"{W}/check4/{name}.png")


def official_dinov3():
    """Meta's own code (github.com/facebookresearch/dinov3) with the same weights, renamed back from timm's names."""
    from safetensors.torch import load_file
    sys.path.insert(0, f"{W}/weights/dinov3_code")
    from dinov3.hub.backbones import dinov3_vitl16, Weights
    m = dinov3_vitl16(pretrained=False, weights=Weights.SAT493M)
    m.init_weights() if hasattr(m, "init_weights") else None
    own, new = m.state_dict(), {}
    for k, v in load_file(EX.WEIGHTS["dinov3_sat_vitl"]).items():
        n = k.replace("reg_token", "storage_tokens").replace("gamma_1", "ls1.gamma").replace("gamma_2", "ls2.gamma")
        assert n in own and own[n].shape == v.shape, f"no place for {k} in the official model"
        new[n] = v
    left = sorted(set(own) - set(new))
    for n in left:                               # timm drops these: zero qkv biases, training-only parts, fixed buffers
        if n.endswith("attn.qkv.bias"):
            new[n] = torch.zeros_like(own[n])
        else:
            assert n.startswith(("mask_token", "local_cls_norm", "rope_embed.periods")) or n.endswith("bias_mask"), n
            new[n] = own[n]
    m.load_state_dict(new, strict=True)
    print("official DINOv3: filled in", sorted({n.split(".")[-1] if n.startswith("blocks") else n for n in left}))
    return m.eval()


def features(names):
    dev = torch.device("cuda"); img = ten_patches()
    x = (torch.from_numpy(img).permute(0, 3, 1, 2).float() / 255).to(dev)
    assert x.shape == (10, 3, 512, 512), x.shape
    for name in names:
        e = EX.ExtEncoder(name).to(dev); e.train()
        assert not any(q.training for q in e.modules()) and not any(p.requires_grad for p in e.parameters()), "not frozen"
        with torch.no_grad():
            used = []                            # which EO-DINO input adapter runs, in our wrapper and in the package
            hooks = [getattr(e.net, h).register_forward_hook(lambda *_, h=h: used.append(h)) for h in ("rgb_head", "msi_head", "s1_head")] \
                if name == "eodino_rgb" else []
            f = e(x); assert not hooks or used == ["rgb_head"], used
            assert [tuple(t.shape) for t in f] == [(10, 1024, 32, 32)] * 4 and all(t.isfinite().all() for t in f)
            if name == "dinov3_sat_vitl":
                o = official_dinov3().to(dev)
                mean, std = torch.tensor([.430, .411, .296], device=dev), torch.tensor([.213, .156, .143], device=dev)
                g = o.get_intermediate_layers((x - mean[:, None, None]) / std[:, None, None], n=[4, 11, 17, 23], reshape=True, norm=True)
            else:                                # the package's own preprocessing and its own four-layer output
                sys.path.insert(0, f"{W}/weights/eodino/unpacked")
                import EODINOProcessing as P
                y = np.stack([(P.scale_to_training_domain(i.astype(np.float32), "visual_rgb") - P.IMAGENET_MEAN)
                              / (P.IMAGENET_STD + P.NORM_EPS) for i in img]).astype(np.float32)
                used.clear()
                e.net.return_hierarchical = True
                g = e.net(torch.from_numpy(y).permute(0, 3, 1, 2).to(dev))                # (B, 1024 tokens, 4 x 1024)
                e.net.return_hierarchical = False
                [h.remove() for h in hooks]
                assert used == ["rgb_head"], used
                g = [t.transpose(1, 2).reshape(10, 1024, 32, 32) for t in g.chunk(4, dim=-1)]
                last = e.net(torch.from_numpy(y).permute(0, 3, 1, 2).to(dev))
                assert last["x_storage_tokens"].shape[1] == 4 and rel(f[3], last["x_norm_patchtokens"].transpose(1, 2).reshape(10, 1024, 32, 32)) < TOL
            assert len(g) == 4 and all(t.shape == f[0].shape and t.isfinite().all() for t in g), 'bad reference features'
            err = [rel(a, b) for a, b in zip(f, g)]
            print(name, "largest relative error per block", [f"{v:.1e}" for v in err])
            assert all(math.isfinite(v) and v < TOL for v in err), "features differ"
            for r, c in ((3, 25), (20, 6), (31, 0)):                                      # check 4: change one 16-px cell
                z = x.clone(); z[:, :, r * 16:r * 16 + 16, c * 16:c * 16 + 16] = 1 - z[:, :, r * 16:r * 16 + 16, c * 16:c * 16 + 16]
                h = (e(z)[0] - f[0]).norm(dim=1).mean(0)
                assert divmod(int(h.argmax()), 32) == (r, c), (name, (r, c), divmod(int(h.argmax()), 32))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                b = e(x)
            assert all(t.isfinite().all() for t in b), "bf16 features are not finite"
            print(name, "bf16 against fp32, median relative error, last block",
                  f"{float(((b[3].float() - f[3]).norm(dim=1) / f[3].norm(dim=1)).median()):.1e}")
            picture(name, img, f[3])
        print("OK", name, f"{sum(p.numel() for p in e.parameters()) / 1e6:.1f} M parameters", flush=True)
    print("FEATURES_OK")


def table(root, enc, ds):
    f = sorted(glob.glob(f"{root}/{enc}/{ds}_rank*.npz")); assert f, (root, enc, ds)
    z = [np.load(p) for p in f]; k = np.concatenate([p["keys"] for p in z]); c = np.concatenate([p["counts"] for p in z])
    assert len(set(k.tolist())) == len(k); i = np.argsort(k)
    return k[i], c[i], [d["seed"] for d in json.load(open(f"{root}/{enc}/decoders.json"))]


def reproduce(_=None):
    for ds in ("gdcld", "l70k"):
        (k0, c0, s0), (k1, c1, s1) = table(f"{T}/transfer_v3", REF, ds), table(f"{W}/check1", REF, ds)
        assert s0 == s1 == [0, 1, 2] and (k0 == k1).all(), "different patches or seeds"
        print(ds, len(k0), "patches; differing pixel counts:", int((c0 != c1).sum())); assert (c0 == c1).all(), "counts differ"
    print("REPRODUCE_OK")


def readable(_=None):
    import eval_transfer_v3 as ET
    for ds, d, n in (("gdcld", f"{T}/transfer_data_v3/gdcld_val/val", 17729), ("l70k", f"{T}/transfer_data_v3/landslide70k_test/val", 2322)):
        k = 0
        for b in ET.EP.probe_loader(d, 16):
            k += len(b[0]); assert b[1].shape[1:] == (3, 512, 512)
        print(ds, k, "patches"); assert k == n
    print("READABLE_OK")


def scorer(args):                                # args: folder under W, then the encoders that must be there
    for e in args[1:]:
        k, c, seeds = table(f"{W}/{args[0]}", e, "inregion"); assert len(k) == 71621, len(k)
        for i, s in enumerate(seeds):
            root = f"{T}/probe_results_v3" if e == REF and s < 3 else f"{W}/probe_results"
            r = json.load(open(f"{root}/{e}/p100_s{s}.json"))["test_final"]; q = c[:, i].sum(0)
            iou = q[0] / q[:3].sum(); d = abs(iou - r["iou"])
            print(e, s, "pixels that differ:", int(sum(abs(int(a) - r[b]) for a, b in zip(q, ("tp", "fp", "fn", "tn")))), f"IoU difference {d:.1e}")
            assert int(q.sum()) == r["pixels"] and d < 1e-4, "scorer and probe disagree"
    print("SCORER_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("check", choices=["features", "reproduce", "readable", "scorer"])
    ap.add_argument("rest", nargs="*"); a = ap.parse_args()
    globals()[a.check](a.rest)
