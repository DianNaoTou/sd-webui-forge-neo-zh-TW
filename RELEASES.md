# 版本與下載說明

DNT 整合版以繁體中文使用者為主要對象。版號跟隨 Forge Neo 上游，自 2.33 起以 `-dnt.修訂號` 標記整合修訂。測試版本另加 `-test.序號`。日常修改先進入 `neo-test`，確認後再發布至 `neo`。

目前正式分支版本：**2.34-DNT**（[neo](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/tree/neo)）。

目前測試版為 **[2.35-dnt.1-test.1](docs/releases/2.35-dnt.1-test.1.md)**，以 Forge Neo 2.35 為基礎，新增「預測快取」加速模式與批次提示詞編碼，並合併上游修正。Intel 與 NVIDIA 的套件不變。

## 如何選擇

| 選項 | 適用情況 | 下載 |
|---|---|---|
| 最新正式版：2.34-DNT | 一般安裝與後續 Git 更新 | [正式發布頁](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases/latest) |
| 上一正式版：2.33.1-DNT.1 | 回退或比對上一版本 | [上一版發布頁](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases/tag/2.33.1-DNT.1) |
| 測試版 2.35-dnt.1-test.1 | 試用 Forge Neo 2.35 更新 | [測試分支](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/tree/neo-test) · [ZIP 發布紀錄](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases) |

正式版 Release 附件 `neo.zip` 包含精簡 Git 資訊，追蹤 `origin/neo`；測試版附件 `neo-test.zip` 追蹤 `origin/neo-test`。電腦須先安裝 Git，在專案資料夾執行 `git pull` 即可更新對應分支。打包會驗證精確提交、追蹤分支與 checksum，不包含模型、虛擬環境、個人設定或輸出。

**GitHub 自動產生的 Source code ZIP 與 Code → Download ZIP 仍不含 `.git`**；舊 ZIP 不會自動轉成 Git 安裝。需要此功能請下載新版 Release 附件，解壓至新目錄；不要直接覆蓋原有個人資料。舊版本 Tag／附件均保留，不覆寫。

## 本次與歷史說明

- [2.35-dnt.1-test.1 同步 Forge Neo 2.35](docs/releases/2.35-dnt.1-test.1.md)
- [2.34-dnt.1-test.5 補齊繁體中文介面與上游修正](docs/releases/2.34-dnt.1-test.5.md)
- [2.34-dnt.1-test.4 Intel Arc 套件與速度更新](docs/releases/2.34-dnt.1-test.4.md)
- [2.34-dnt.1-test.3 提示詞外掛更新與修正](docs/releases/2.34-dnt.1-test.3.md)
- [2.34-dnt.1-test.2 Anima 加速選項與相容性修正](docs/releases/2.34-dnt.1-test.2.md)
- [2.34-dnt.1-test.1 Forge Neo 2.34 上游同步](docs/releases/2.34-dnt.1-test.1.md)
- [2.34-DNT 正式版](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases/tag/2.34-DNT)
- [2.33.1-DNT.1 正式修正版](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases/tag/2.33.1-DNT.1)
- [2.33.1-DNT 正式版](https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW/releases/tag/2.33.1-DNT)
- [2.33.1-dnt.1-test.2 首次安裝進度修正](docs/releases/2.33.1-dnt.1-test.2.md)
- [2.33.1-dnt.1-test.1 Forge Neo 2.33.1 上游同步](CHANGELOG.md)
- [2.33-dnt.1-test.3 繁中介面更新](docs/releases/2.33-dnt.1-test.3.md)
- [2.33-dnt.1-test.2 插件更新](docs/releases/2.33-dnt.1-test.2.md)
- [2.33-dnt.1-test.1 Forge Neo 2.33 上游同步](docs/releases/2.33-dnt.1-test.1.md)
- [2.32-tw.1-test.4 歷史測試版](docs/releases/2.32-tw.1-test.4.md)
- [2.31-tw.1：歷史更新與已知限制](docs/releases/2.31-tw.1.md)
- [2.30-tw.1：歷史更新與已知限制](docs/releases/2.30-tw.1.md)
- [2.29.2-tw.1：歷史更新與已知限制](docs/releases/2.29.2-tw.1.md)
- [2.29.1-tw.1：首個穩定版保存紀錄](docs/releases/2.29.1-tw.1.md)
- [完整更新紀錄](CHANGELOG.md)

## Git 安裝與更新

全新安裝正式版：

```bat
git clone --branch neo https://github.com/DianNaoTou/sd-webui-forge-neo-zh-TW.git
cd sd-webui-forge-neo-zh-TW
```

已在正式分支的使用者，先關閉 WebUI，再執行：

```bat
git branch --show-current
git pull --ff-only
```

第一個指令應顯示 `neo`。若顯示 `neo-test`，更新的是測試版；不想改動現有測試目錄時，請另開資料夾安裝正式版。若 Git 提示本機修改或無法快轉，保留修改並處理差異，勿直接強制重設。

要使用固定舊版，建議在獨立資料夾下載固定 ZIP；Git 使用者可另行複製儲存庫後，切換至提交 `fecbe6bf666a102680fcfe0626eae91a60fe0122`，不要在原有使用環境直接回退相依套件。

## 版本呈現

正式版介面顯示 `neo 2.34-DNT`，測試分支顯示 `neo 2.35-dnt.1-test.1`。品牌名稱與正式版使用大寫 **DNT**，測試版字串使用小寫 `dnt`。歷史版本沿用原版號與標籤。

## 發布紀錄規則

每次正式發布記錄上游基準、整合版新增／修正、實測結果及已知限制。正式版本使用固定 Tag／Release 保存；共同工作紀錄另記錄修改過程，不取代給使用者看的更新說明。

更新前正式分支提交 `7008f298b9c113a954bbdba92859ad82d50ab68b` 保存於 `archive/2.29.2-tw.1`，原固定 Tag／Release 不移動。發布 workflow 僅在正式 `neo` 分支更新時執行，回歸通過後依版本檔與本版文件建立固定 Tag／Release；相同版本的既有 Release 不覆寫。
