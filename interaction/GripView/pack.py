from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
with zipfile.ZipFile(root/'touchlab_tissue.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted((root/'touchlab_tissue').iterdir()):
        if p.suffix in ('.py','.npz'):z.write(p,'touchlab_tissue/'+p.name)
with zipfile.ZipFile(root/'touchlab_tissue.zip') as z:assert z.testzip() is None

