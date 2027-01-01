"""Can the feature comparison of checks 2-3 fail? Same code path, with deliberate errors. No labels, no scores."""
import inspect, sys
sys.path.insert(0, "/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code")
import torch, checks_ext as C, ext_encoders as EX
dev = torch.device("cuda"); img = C.ten_patches(); x = (torch.from_numpy(img).permute(0, 3, 1, 2).float() / 255).to(dev)
print("input", tuple(x.shape), "range", float(x.min()), float(x.max()), "distinct images", len({i.tobytes() for i in img}))
N = list(EX.STAGES)
def z(x, m, s): return (x - torch.tensor(m, device=dev)[:, None, None]) / torch.tensor(s, device=dev)[:, None, None]
def show(t, f, g): print(f"  {t:48s}", [f"{C.rel(a, b):.2e}" for a, b in zip(f, g)], "bitwise equal" if all(torch.equal(a, b) for a, b in zip(f, g)) else "")
S = ((.430, .411, .296), (.213, .156, .143)); I = ((.485, .456, .406), (.229, .224, .225))
with torch.no_grad():
    e = EX.ExtEncoder("dinov3_sat_vitl").to(dev); o = C.official_dinov3().to(dev)
    print("ours:", inspect.getfile(type(e.net)), "| reference:", inspect.getfile(type(o)))
    print("shared weight memory:", bool({p.data_ptr() for p in e.parameters()} & {p.data_ptr() for p in o.parameters()}))
    f = e(x); r = lambda y, n=N: o.get_intermediate_layers(y, n=n, reshape=True, norm=True)
    print("token norm, mean per block", [round(float(t.norm(dim=1).mean()), 2) for t in f])
    show("DINOv3 correct", f, r(z(x, *S)))
    show("wrong: ImageNet normalisation", f, r(z(x, *I)))
    show("wrong: blocks 5, 11, 17, 23", f, r(z(x, *S), [5, 11, 17, 23]))
    show("wrong: channels BGR", f, r(z(x.flip(1), *S)))
    o.blocks[2].attn.qkv.weight.data *= 1.01; show("wrong: one weight matrix 1 % larger", f, r(z(x, *S)))
    del o
    e2 = EX.ExtEncoder("eodino_rgb").to(dev); f = e2(x); g = e2.net.vit
    h = lambda y: g.get_intermediate_layers(y, n=N, reshape=True, norm=True)
    show("EO-DINO correct", f, h(z(x, *I)) ); show("wrong: DINOv3 normalisation", f, h(z(x, *S)))
print("CONTROL_DONE")
