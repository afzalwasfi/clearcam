# PyInstaller recipe: a folder, not a single file, so the app starts fast.
analysis = Analysis(
    ["run.pyw"],
    datas=[("assets", "assets"), ("models", "models"), ("driver", "driver"),
           ("licenses", "licenses"), ("LICENSE", ".")],
    hiddenimports=["pystray._win32"],
    excludes=["unittest", "pydoc", "pip", "setuptools", "numpy.testing", "PIL.ImageQt"],
)
# Not needed: OpenCV's video file reader and Pillow's AVIF support.
analysis.binaries = [item for item in analysis.binaries if "opencv_videoio_ffmpeg" not in item[0] and "_avif" not in item[0]]
exe = EXE(PYZ(analysis.pure), analysis.scripts, exclude_binaries=True, name="ClearCam",
          console=False, icon="assets/icon.ico", upx=False)
COLLECT(exe, analysis.binaries, analysis.datas, name="ClearCam", upx=False)
