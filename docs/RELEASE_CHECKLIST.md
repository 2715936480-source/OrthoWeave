# OrthoWeave `v0.1.0` 手动发版核对清单

本清单供维护者在完成最终人工审查后，手动将 `0.1.0-dev` 冻结并发布为 `v0.1.0`。

## 1. 版本号冻结（需同步修改）

- [ ] `pyproject.toml`：`version = "0.1.0-dev"` → `version = "0.1.0"`
- [ ] `src/orthoweave/__init__.py`：`__version__ = "0.1.0-dev"` → `__version__ = "0.1.0"`
- [ ] `CHANGELOG.md`：将 `[Unreleased]` 条目归档至 `## [0.1.0] - YYYY-MM-DD`
- [ ] `README.md` 与 `OFFLINE_INSTALL.md` 模板中的 `0.1.0-dev` 文案按需更新为 `0.1.0`

## 2. 本地全量回归与自检

在 `.venv` 中依次执行并确认全部通过、零警告：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v -W error::DeprecationWarning -W error::PendingDeprecationWarning
.\.venv\Scripts\orthoweave.exe --version
.\.venv\Scripts\orthoweave.exe doctor
.\.venv\Scripts\orthoweave.exe profiles
.\.venv\Scripts\orthoweave.exe bench --size 2048 --tile-size 512 --overlap 64
```

- [ ] 上述所有命令返回退出码 `0`
- [ ] `orthoweave doctor` 确认 `PROJ Net Enabled : False` 且 `Smoke Test : PASS`

## 3. Windows 离线交付包构建与断网实测

```powershell
.\.venv\Scripts\python.exe scripts\build_offline_bundle.py --zip
```

- [ ] 在无外网环境（或干净临时虚拟环境）解压并执行 `pip install --no-index --find-links=wheels orthoweave`
- [ ] 在干净环境中执行 `orthoweave doctor` 通过
- [ ] 核对 `SHA256SUMS.txt` 与实际 `.whl` 文件一一对应

## 4. Git 工作区检查、提交与打 Tag（人工执行）

```powershell
git status -s
git add -A
git commit -m "release: v0.1.0"
git tag -a v0.1.0 -m "OrthoWeave v0.1.0"
```

- [ ] 确认工作区未混入 `.venv/`、`dist/`、`*.zip`、`*.whl`、`*.tif`、`*.gpkg`、`outputs/`
- [ ] 推送代码与 Tag 后确认 GitHub Actions 双平台 CI 全绿
