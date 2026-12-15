"""Build private, one-fold Stage H notebooks with pinned general-purpose weights."""
import argparse
import hashlib
import json
from pathlib import Path

from build_notebooks import ROOT, OWNER, DATASET, WEIGHTS, cell, common_cells, stage, write_notebook

TIMM_VERSION = "1.0.22"
RECIPE_REVISION = "r4"
MODELS = {
    "H0": ("convnext_tiny",224,32,None,
           "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"),
    "H1": ("convnext_base.fb_in22k_ft_in1k",288,16,
           "67758fcbcf9f007ec7630bf8636b74a8f24e52a0",
           "4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381"),
    "H2": ("convnextv2_base.fcmae_ft_in22k_in1k_384",384,8,
           "bea9dc139d5981aff6ce4d6d9690086e45ad8b56",
           "972bcbb8d9965eca7a2f72d9592f54dfc890f9e6aef920cea4269963f46f2f42"),
    "H3": ("vit_base_patch14_dinov2.lvd142m",224,16,
           "4685c99dabffe5affac90bd99dbffd25801ae58d",
           "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"),
    "H4": ("eva02_base_patch14_224.mim_in22k",224,16,
           "0ecfe3fab2be96198054b55157bd448097ba1828",
           "a8f6984e7baf3d935b3c0d834e3fe1df5ebfe1d91f2e034041d1e0bf0afbed7b"),
    "H5": ("tf_efficientnetv2_m.in21k_ft_in1k",384,8,
           "631698f40fee81ab20478c0724337f1b21c06b28",
           "89f0067e609fbbc103098d5b033fdd093a59076fb5ecb06bcbab63d1e9ccb64b"),
    "V2L": ("convnextv2_large.fcmae_ft_in22k_in1k_384",384,8,
            "4b4ce03d1a7a884ac2242b5fadcf7f0e55a66482",
            "075703d09f806c09597fa3d68d8c6733a18ba1126adfbc1de97f8eb096402c2f"),
}
m, _, _, rev, sha = MODELS["H3"]
MODELS["H3b"] = (m,336,8,rev,sha)

BOOTSTRAP = '''
from importlib.metadata import PackageNotFoundError, version
import subprocess
import sys

try:
    installed = version("timm")
except PackageNotFoundError:
    installed = None
if installed != TIMM_VERSION:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                    f"timm=={TIMM_VERSION}"], check=True)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
import timm
from huggingface_hub import hf_hub_download
assert timm.__version__ == TIMM_VERSION
'''

def build(exp, phase, fold=0, teachers=None, resume=None, pseudo_policy="volume", *, final=False):
    model, size, batch, revision, weight_sha = MODELS[exp]
    transformer = model.startswith(("vit_", "eva02_"))
    source = (ROOT/"src/stage_h.py").read_text()
    plan_sha = hashlib.sha256((ROOT/"artifacts/recipe-study/fold_plan.csv").read_bytes()).hexdigest()
    code_sha = hashlib.sha256((ROOT/"src/an2dl.py").read_bytes() + source.encode()).hexdigest()
    spec = dict(exp=exp,model=model,size=size,batch=batch,revision=revision,weight_sha=weight_sha,
                lr=5e-5 if transformer else 1e-4,head_lr=1e-3,layer_decay=.85 if transformer else 1.0,
                warmup_epochs=2 if transformer else 1,cosine_floor=.05,
                transformer=transformer,drop_path=.10,effective_batch=32,weight_decay=.05,smoothing=.05,
                epochs=30,patience=None if exp=="H1" and phase=="screen" else 10,
                gate_epoch=5,gate_f1=.72,seed=2627,
                timm=TIMM_VERSION,code_sha=code_sha,recipe_revision=RECIPE_REVISION)
    if final and exp=="V2L":
        spec.update(epochs=25,patience=None,drop_path=.2,pseudo_fold0_gate=True,fold0_promotion_f1=.8446,
                    checkpoint_on_oom=True,reduce_backbone_on_spike=True)
    header = (f"SPEC={spec!r}\nPLAN_SHA={plan_sha!r}\nFOLD={fold!r}\n"
              f"TEACHERS={teachers or {}!r}\nSCREEN={phase == 'screen'!r}\nRESUME={resume!r}\n"
              f"PSEUDO_POLICY={pseudo_policy!r}\n"
              f"TIMM_VERSION={TIMM_VERSION!r}\n")
    suffix = "screen" if phase == "screen" else f"{phase}-f{fold}"
    revision_tag = "final" if final else RECIPE_REVISION
    name = f"{exp.lower()}-{revision_tag}-{suffix}"
    slug = "an2dl-" + name
    base_name = f"{exp.lower()}-final" if final else exp.lower()
    path = ROOT/"notebooks"/f"cv_{base_name}-{suffix}.ipynb"
    write_notebook(path,[cell(f"# Stage {exp} {phase} fold {fold}","markdown"),*common_cells(),
                         cell(header+BOOTSTRAP),cell(source),cell("run_stage_h()")])
    deps = [f"{OWNER}/an2dl-recipe-e03-f1", *(f"{OWNER}/{name}" for name in (teachers or {}))]
    if resume:
        deps.append(f"{OWNER}/{resume}")
    dest = Path("/tmp")/slug
    stage(dest,path,slug,f"AN2DL {exp} {revision_tag} {suffix}",[DATASET,WEIGHTS] if exp=="H0" else [DATASET],deps)
    metadata = dest/"kernel-metadata.json"
    config = json.loads(metadata.read_text())
    config["enable_internet"] = True
    metadata.write_text(json.dumps(config,indent=2)+"\n")
    return name, spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp",choices=MODELS)
    args = parser.parse_args()
    build(args.exp,"screen")
