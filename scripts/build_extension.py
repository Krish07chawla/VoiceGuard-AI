"""Package the same offline browser models as an unpacked Chrome extension."""
import shutil, pathlib
dst=pathlib.Path('extension-build')
shutil.copytree('browser/dist',dst,dirs_exist_ok=True)
for f in pathlib.Path('extension').iterdir():shutil.copy2(f,dst/f.name)
print("Load extension-build through chrome://extensions → Developer mode → Load unpacked")
