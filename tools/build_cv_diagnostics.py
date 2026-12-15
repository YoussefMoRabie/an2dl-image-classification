"""Create a private train-versus-test domain-shift notebook."""
from pathlib import Path
from build_notebooks import ROOT, DATASET, WEIGHTS, cell, common_cells, stage, write_notebook

CODE = '''
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

inputs = Path("/kaggle/input")
output = Path("/kaggle/working")
device = torch.device("cuda")
assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
root = find_data_root(inputs)
train, test = read_metadata(root, include_test=True)
model = make_model("convnext_tiny", True, inputs).to(device).eval()
seed_process(2627)

@torch.inference_mode()
def extract(frame, folder):
    dataset = GalaxyDataset(frame.id, 224, directory=root/folder)
    batches = make_loader(dataset,64,device,4,2627)
    parts, brightness, contrast = [], [], []
    for x, _, _ in batches:
        intensity = x * torch.tensor(STD)[None,:,None,None] + torch.tensor(MEAN)[None,:,None,None]
        brightness.append(intensity.mean((2,3)).numpy())
        contrast.append(intensity.std((2,3)).numpy())
        with amp(device):
            z = model.avgpool(model.features(image_batch(x, device))).flatten(1)
        parts.append(z.float().cpu().numpy())
    return tuple(np.concatenate(blocks) for blocks in (parts,brightness,contrast))

a,b = [extract(frame, folder) for frame,folder in ((train,"train"),(test,"test"))]
labels = np.r_[np.zeros(len(train)),np.ones(len(test))]
folds = list(StratifiedKFold(5, shuffle=True, random_state=2627).split(labels,labels))
probs = cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
    np.concatenate([a[0],b[0]]),labels,cv=folds,method="predict_proba")[:,1]
auc = roc_auc_score(labels,probs)
fold_auc = [roc_auc_score(labels[idx],probs[idx]) for _,idx in folds]
fig, axes = plt.subplots(2,3,figsize=(11,6),layout="constrained")
for i, title in enumerate(("Brightness","Contrast"),1):
    for c,channel in enumerate("RGB"):
        ax = axes[i-1,c]
        bins = np.linspace(0,max(a[i][:,c].max(),b[i][:,c].max()),41)
        ax.hist(a[i][:,c],bins,density=True,histtype="step",label="Train")
        ax.hist(b[i][:,c],bins,density=True,histtype="step",label="Test")
        ax.set_title(f"{title}, {channel}")
        ax.legend()
fig.savefig(output/"domain_shift.png",dpi=150)
report = {"auc":auc,"fold_auc":fold_auc,"fold_auc_sd":float(np.std(fold_auc)),
          "train_brightness":a[1].mean(0).tolist(),"test_brightness":b[1].mean(0).tolist(),
          "train_contrast":a[2].mean(0).tolist(),"test_contrast":b[2].mean(0).tolist()}
if auc > .6:
    report["augmentation_to_test"] = "Brightness and contrast jitter and mild simulated noise, evaluated using original grouped OOF labels."
dump_json(output/"adversarial_validation.json",report)
print(report,flush=True)
'''

if __name__ == "__main__":
    name="an2dl-cv-a0"
    notebook=ROOT/"notebooks/A0_domain_shift.ipynb"
    write_notebook(notebook,[cell("# Adversarial validation","markdown"),*common_cells(),cell(CODE)])
    stage(Path("/tmp")/name,notebook,name,"AN2DL CV A0 Domain Shift",[DATASET,WEIGHTS])
