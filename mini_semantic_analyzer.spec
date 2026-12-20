# -*- mode: python ; coding: utf-8 -*-
"""
mini_semantic_analyzer.spec
PyInstaller spec for Mini Semantic Analyzer – produces a single .exe
"""

import sys
from PyInstaller.utils.hooks import collect_all

block_cipher = None

# Collect all Flask / Werkzeug / Jinja2 / MarkupSafe data files & submodules
flask_datas, flask_binaries, flask_hiddenimports = collect_all("flask")
werkzeug_datas, werkzeug_binaries, werkzeug_hiddenimports = collect_all("werkzeug")
jinja2_datas, jinja2_binaries, jinja2_hiddenimports = collect_all("jinja2")
markupsafe_datas, markupsafe_binaries, markupsafe_hiddenimports = collect_all("markupsafe")

all_datas    = flask_datas    + werkzeug_datas    + jinja2_datas    + markupsafe_datas
all_binaries = flask_binaries + werkzeug_binaries + jinja2_binaries + markupsafe_binaries
all_hidden   = (
    flask_hiddenimports
    + werkzeug_hiddenimports
    + jinja2_hiddenimports
    + markupsafe_hiddenimports
    + [
        "ast",
        "re",
        "json",
        "os",
        "sys",
        "socket",
        "threading",
        "webbrowser",
        "time",
        "dataclasses",
        "typing",
        "enum",
        "collections",
        "itertools",
        "functools",
        "string",
        "math",
        "io",
        "pathlib",
    ]
)

a = Analysis(
    ["launcher.py"],          # entry point
    pathex=["."],
    binaries=all_binaries,
    datas=all_datas,
    hiddenimports=all_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "numpy", "pandas", "PIL"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="MiniSemanticAnalyzer",        # output filename
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,                           # compress with UPX if available
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,                       # keep console so users can see logs
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
