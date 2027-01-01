"""The two public frozen encoders of TEST_PLAN_FROZEN_DINOV3_EODINO.md (v1.0 and amendment 1), behind the interface of
probe_v3.ChronoSatEncoder: [0, 1] RGB in, four feature maps (B, 1024, H/16, W/16) out.

Both: blocks 4, 11, 17, 23 counted from 0, the model's own final layer norm on every map, class and register tokens
dropped, all weights frozen and the module always in eval mode (Lightning calls .train() on the whole model).
"""
import importlib.util, os, sys
import torch, torch.nn as nn

W = os.environ.get("EXT_ROOT", "/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines")
STAGES, DIM = (4, 11, 17, 23), 1024
NAMES = ("dinov3_sat_vitl", "eodino_rgb")
WEIGHTS = {"dinov3_sat_vitl": f"{W}/weights/dinov3_sat_vitl_timm/model.safetensors",
           "eodino_rgb": f"{W}/weights/eodino/unpacked/eodino_vitl16.pt"}


def load_dinov3():
    import timm
    from safetensors.torch import load_file
    m = timm.create_model("vit_large_patch16_dinov3.sat493m", pretrained=False, num_classes=0)
    m.load_state_dict(load_file(WEIGHTS["dinov3_sat_vitl"]), strict=True)      # every key must match
    assert m.num_prefix_tokens == 5 and m.embed_dim == DIM and len(m.blocks) == 24, "unexpected DINOv3 layout"
    return m


def eodino_module():
    """The package's own model file, imported by path (read in full on 2026-12-16; it only defines modules)."""
    p = f"{W}/weights/eodino/unpacked/EODINOModel.py"
    spec = importlib.util.spec_from_file_location("EODINOModel", p)
    mod = importlib.util.module_from_spec(spec); sys.modules["EODINOModel"] = mod; spec.loader.exec_module(mod)
    return mod


def load_eodino():
    M = eodino_module()
    m = M.EODINO(); m.vit.init_weights()
    ck = torch.load(WEIGHTS["eodino_rgb"], map_location="cpu", weights_only=True)   # tensors only, no pickled code
    m.load_state_dict(M.resolve_eodino_state_dict(ck, state_key="student_backbone" if "student_backbone" in ck else None),
                      strict=True)
    assert m.vit.n_storage_tokens == 4 and list(m.HIERARCHICAL_LAYERS) == list(STAGES), "unexpected EO-DINO layout"
    return m


class ExtEncoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        assert name in NAMES, name
        self.name, self.dim, self.feature_stages = name, DIM, STAGES
        if name == "dinov3_sat_vitl":
            self.net, mean, std = load_dinov3(), (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)
        else:                                    # the package divides by std + 1e-6
            self.net, mean, std = load_eodino(), (0.485, 0.456, 0.406), tuple(s + 1e-6 for s in (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        for p in self.parameters():
            p.requires_grad = False
        self.train(False)

    def train(self, mode=True):                  # stay in eval mode whatever the caller asks
        return super().train(False)

    def forward(self, imgs):
        x = (imgs - self.mean) / self.std
        if self.name == "dinov3_sat_vitl":
            f = self.net.forward_intermediates(x, indices=list(STAGES), norm=True, output_fmt="NCHW",
                                               intermediates_only=True)
        else:
            pe = self.net.vit.patch_embed
            pe._wvs, pe._force_msi = None, False                                # three bands -> RGB adapter
            f = self.net.vit.get_intermediate_layers(x, n=list(STAGES), reshape=True, norm=True)
        assert len(f) == 4
        return list(f)
