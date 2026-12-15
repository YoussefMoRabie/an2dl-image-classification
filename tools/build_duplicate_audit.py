"""Find exact, dihedral and tiny-pixel train/test duplicates."""
from pathlib import Path
from build_notebooks import ROOT, DATASET, cell, common_cells, stage, write_notebook

CODE = '''
from scipy.spatial import cKDTree
root = find_data_root(Path("/kaggle/input"))
out = Path("/kaggle/working")
train, test = read_metadata(root, include_test=True)
reference = load_images(root/"train", train.id, threads=12)
tolerance = 3

def blocks(array):
    return array.reshape(4,64,4,64,3).mean(axis=(1,3)).ravel()

tree = cKDTree(np.stack([blocks(rgb) for rgb in reference]))
matches, conflicts = [], []
for index, image_id in enumerate(test.id):
    image = read_rgb(root/"test"/f"{image_id}.png")
    found = {}
    for k in range(4):
        rotated = np.rot90(image,k)
        for flip in (False,True):
            transformed = rotated[:,::-1] if flip else rotated
            query = blocks(transformed)
            aligned = transformed.astype(np.int16)
            for j in tree.query_ball_point(query,tolerance + 1e-9,p=np.inf):
                delta = np.abs(aligned - reference[j])
                maximum = int(delta.max())
                if maximum > tolerance:
                    continue
                match = (maximum,float(delta.mean()),k,int(flip))
                if j not in found or match < found[j]:
                    found[j] = match
    if found:
        labels = {int(train.label.iloc[j]) for j in found}
        if len(labels) == 1:
            j = min(found, key=found.get)
            maximum, mean, rotation, flip = found[j]
            kind = "near" if maximum else ("dihedral_exact" if rotation or flip else "exact")
            matches.append(dict(id=image_id,label=labels.pop(),train_id=train.id.iloc[j],
                                kind=kind,max_pixel_delta=maximum,mean_pixel_delta=mean,
                                rotation=rotation,flip=flip))
        else:
            conflicts.append(dict(id=image_id,train_ids=[train.id.iloc[j] for j in found],
                                  labels=sorted(labels)))
    if (index+1)%1000 == 0:
        print(f"Checked {index+1}/{len(test)}; matched {len(matches)}",flush=True)
table = pd.DataFrame(matches,columns=["id","label","train_id","kind","max_pixel_delta",
                                     "mean_pixel_delta","rotation","flip"])
assert table.id.is_unique and table.id.isin(test.id).all()
table.to_csv(out/"duplicate_label_overrides.csv",index=False)
dump_json(out/"duplicate_audit.json",dict(train_rows=len(train),test_rows=len(test),
          max_rgb_delta=tolerance,counts=table.kind.value_counts().to_dict(),
          matched=len(table),conflicting=len(conflicts),conflicts=conflicts))
'''
if __name__ == "__main__":
    slug="an2dl-cv-duplicate-audit"
    nb=ROOT/"notebooks/Train_Test_Duplicate_Audit.ipynb"
    write_notebook(nb,[cell("# Train–test duplicate audit","markdown"),*common_cells(),cell(CODE)])
    stage(Path("/tmp")/slug,nb,slug,"AN2DL CV Duplicate Audit",[DATASET],gpu=False)
