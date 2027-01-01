#!/usr/bin/env python3
"""probe_v3.py (MD5 d5b37a70, imported, NOT changed) with one of the two public encoders.

Only three things are replaced: the encoder, the decoder's input width (1024, not 1280) and the checkpoint loading,
which ext_encoders.py does strictly. Data, loss, optimiser, schedule, validation and test code are probe_v3's own.
  torchrun --nproc_per_node=2 probe_ext.py --ext_encoder dinov3_sat_vitl <all arguments of probe_v3.py>
--smoke stops after the fit (check 5): no test patch is read and no score is written.
"""
import hashlib, math, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"]
import probe_v3 as PV
import ext_encoders as EX

assert hashlib.md5(open(PV.__file__, "rb").read()).hexdigest() == "d5b37a709e9906803fc26ac234276b31", "probe_v3 changed"
i = sys.argv.index("--ext_encoder"); NAME = sys.argv[i + 1]; del sys.argv[i:i + 2]
assert NAME in EX.NAMES, NAME
SMOKE = "--smoke" in sys.argv
if SMOKE:
    sys.argv.remove("--smoke")
assert "--random_encoder" not in sys.argv and "full_finetune" not in sys.argv

_Decoder = PV.UPerNetDecoder
PV.ChronoSatEncoder = lambda **kw: EX.ExtEncoder(NAME)
PV.UPerNetDecoder = lambda in_dim, **kw: _Decoder(in_dim=EX.DIM, **kw)
PV.default_feature_stages = lambda depth: EX.STAGES


def _loaded(self, ckpt_path):
    assert ckpt_path == EX.WEIGHTS[NAME], f"--ckpt must name the file that is loaded: {EX.WEIGHTS[NAME]}"
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"[INIT] {NAME}: {ckpt_path} loaded strictly; stages {EX.STAGES}", flush=True)


PV.MAELandslideProbeUPerNet._load_pretrained = _loaded


class SmokeDone(Exception):
    pass


if __name__ == "__main__":
    if not SMOKE:
        PV.main()
    else:
        _Trainer = PV.pl.Trainer

        class EveryStep(PV.pl.Callback):
            n = 0

            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs     # either form, by Lightning version
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"loss is not finite at step {batch_idx}")
                EveryStep.n += 1

        class Trainer(_Trainer):
            def __init__(self, **kw):
                super().__init__(**dict(kw, limit_val_batches=2, callbacks=kw["callbacks"] + [EveryStep()]))

            def validate(self, *a, **k):                         # called only for the test sets, after the fit
                raise SmokeDone(float(self.callback_metrics["train_loss"]))

        PV.pl.Trainer = Trainer
        try:
            PV.main()
        except SmokeDone as e:
            if EveryStep.n != 50 or not math.isfinite(e.args[0]):
                raise SystemExit(f"smoke run: {EveryStep.n} steps, loss {e.args[0]}")
            print(f"SMOKE_OK {NAME} 50 finite steps, mean loss {e.args[0]:.4f}", flush=True)
        else:
            raise SystemExit("smoke run did not stop before the test evaluation")
