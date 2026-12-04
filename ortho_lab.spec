# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_all


datas = []
binaries = []
hiddenimports = []

for package in ("rawpy", "tkinterdnd2"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

block_cipher = None

a = Analysis(
    ["ortho_lab.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "pandas",
        "pytest",
        "IPython",
        "jupyter",
        "notebook",
        "scipy.tests",
        "PIL.tests",
        "tkinter.test",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Test packages and development-only modules inflate the bundle without being used
# by the application. This keeps package discovery explicit and leaves runtime
# packages such as numpy, scipy, rawpy and PIL intact.
for toc_name in ("binaries", "datas"):
    toc = getattr(a, toc_name)
    setattr(
        a,
        toc_name,
        [
            entry
            for entry in toc
            if not any(
                marker in entry[0].lower()
                for marker in (
                    ".tests.",
                    "\\tests\\",
                    "/tests/",
                    "__pycache__",
                )
            )
        ],
    )

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="OrthoLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
