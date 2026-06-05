<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" />
  <img src="https://img.shields.io/badge/Dependencies-Zero-success.svg" alt="Zero Dependencies" />
  <img src="https://img.shields.io/badge/Tests-78%20Passing-brightgreen.svg" alt="78 Tests Passing" />
</p>

<h1 align="center">SwarmOracle</h1>

<p align="center">
  <b>轻量级群体智能预测引擎 CLI 工具</b>
</p>

<p align="center">
  <a href="#zh-cn">简体中文</a> |
  <a href="#zh-tw">繁體中文</a> |
  <a href="#en">English</a>
</p>

---

<a id="zh-cn"></a>

## 🎉 项目介绍

**SwarmOracle** 是一款基于群体智能算法的轻量级预测引擎，以纯 Python 实现、**零外部依赖**为核心设计理念，为数值回归、分类预测和趋势分析提供开箱即用的 CLI 工具。

### 解决的痛点

- 传统机器学习框架（如 scikit-learn、TensorFlow）体积庞大、依赖复杂，在资源受限环境或快速原型验证中显得过于笨重
- 群体智能算法的学术实现往往分散且缺乏统一的工程化封装，难以直接用于实际项目
- 现有工具缺少对多种群体智能算法的横向对比基准测试能力

### 差异化亮点

- **零依赖设计**：仅使用 Python 标准库，无需 `pip install` 任何第三方包，克隆即用
- **四算法合一**：集成 PSO、ACO、FA、AFSA 四种经典群体智能算法，统一接口调用
- **三种预测模式**：覆盖数值回归、分类预测、趋势分析三大场景
- **内置终端可视化**：无需 matplotlib 等绘图库，直接在终端输出散点图、柱状图和收敛曲线
- **78 个单元测试全部通过**：代码质量有保障，适合作为学习和二次开发的基座

---

## ✨ 核心特性

- 🧠 **四种群体智能算法**：PSO（粒子群优化）、ACO（蚁群优化）、FA（萤火虫算法）、AFSA（人工鱼群算法），覆盖主流群体智能优化方法
- 📊 **三种预测模式**：数值回归（Numerical）、分类预测（Classification）、趋势分析（Trend），满足不同业务场景需求
- 🖥️ **终端可视化引擎**：内置 ASCII 图表渲染，支持散点图、柱状图、收敛曲线对比图，**无需任何绘图依赖**
- ⚡ **零外部依赖**：纯 Python 标准库实现，`git clone` 后直接运行，适合离线环境与嵌入式部署
- 🔬 **基准测试框架**：内置 Sphere、Rastrigin 等标准测试函数，支持多算法多轮对比，一键生成性能报告
- ⚙️ **灵活的配置系统**：支持 JSON 配置文件导出/导入/校验，可精细调优每种算法的超参数
- 🧪 **完善的测试覆盖**：78 个单元测试全部通过，保障算法正确性与工程可靠性
- 📐 **统一接口设计**：所有算法共享相同的 `optimize()` 接口签名，切换算法只需更改一个参数

---

## 🚀 快速开始

### 环境要求

- Python 3.8 或更高版本
- 无需安装任何第三方依赖

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
```

### 运行示例

```bash
# 查看帮助信息
python -m swarm_oracle.cli --help

# 数值回归预测（使用 PSO 算法）
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# 分类预测
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# 趋势分析
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# 运行基准测试
python -m swarm_oracle.cli benchmark --seed 42

# 可视化所有算法的收敛过程
python -m swarm_oracle.cli visualize --seed 42

# 查看当前配置
python -m swarm_oracle.cli config show
```

---

## 📖 详细使用指南

### `predict` — 预测命令

`predict` 是 SwarmOracle 的核心命令，支持三种预测模式：

```bash
# 数值回归：拟合 y = 2.5*x1 + 1.3*x2 + 0.5（内置演示数据）
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# 使用自定义 CSV 数据进行数值预测
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --data my_data.csv --seed 42

# 分类预测：二分类任务（内置演示数据）
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# 趋势分析：时间序列趋势预测
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# 开启终端可视化
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --visualize --seed 42
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--mode`, `-m` | 预测模式：`numerical` / `classification` / `trend` | `numerical` |
| `--algorithm`, `-a` | 算法选择：`pso` / `aco` / `fa` / `afsa` | `pso` |
| `--data`, `-d` | 数据文件路径（CSV/JSON），不指定则使用内置演示数据 | 无 |
| `--seed`, `-s` | 随机种子，保证结果可复现 | 无 |
| `--config-file`, `-c` | JSON 配置文件路径 | 无 |
| `--visualize`, `-v` | 启用终端可视化输出 | 关闭 |

### `benchmark` — 基准测试命令

对比所有算法在标准测试函数上的表现：

```bash
# 运行所有测试函数的基准测试（默认 3 轮）
python -m swarm_oracle.cli benchmark --seed 42

# 仅测试 Sphere 函数
python -m swarm_oracle.cli benchmark --function sphere --runs 5 --seed 42

# 仅测试 Rastrigin 函数，并开启可视化
python -m swarm_oracle.cli benchmark --function rastrigin --visualize --seed 42
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--function`, `-f` | 测试函数：`sphere` / `rastrigin` / `all` | `all` |
| `--runs`, `-r` | 每种算法的运行轮数 | `3` |
| `--seed`, `-s` | 随机种子 | 无 |
| `--config-file`, `-c` | JSON 配置文件路径 | 无 |
| `--visualize`, `-v` | 启用终端可视化输出 | 关闭 |

### `visualize` — 可视化命令

在终端中渲染所有算法的收敛曲线对比图和柱状图：

```bash
# 可视化所有算法在 Sphere 函数上的优化过程
python -m swarm_oracle.cli visualize --seed 42
```

输出包含：
- 每种算法的独立收敛曲线
- 四种算法的对比收敛曲线
- 汇总表格
- 最优适应度柱状图

### `config` — 配置管理命令

管理 SwarmOracle 的运行配置：

```bash
# 查看当前配置
python -m swarm_oracle.cli config show

# 导出配置到 JSON 文件
python -m swarm_oracle.cli config export --output my_config.json

# 校验配置文件是否合法
python -m swarm_oracle.cli config validate --config-file my_config.json
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `action` | 操作类型：`show` / `export` / `validate` | `show` |
| `--config-file`, `-c` | JSON 配置文件路径 | 无 |
| `--output`, `-o` | 导出文件路径（仅 export 模式） | `swarm_oracle_config.json` |

---

## 💡 设计思路与迭代规划

### 技术选型原因

| 决策 | 原因 |
|------|------|
| **纯 Python 标准库** | 消除环境配置成本，实现真正的"克隆即用"，降低用户上手门槛 |
| **CLI 优先设计** | 群体智能算法的典型使用场景是实验和原型验证，CLI 是最高效的交互方式 |
| **终端可视化** | 避免 matplotlib 等重型依赖，在 SSH 远程服务器等无 GUI 环境中也能直观查看结果 |
| **四种算法统一接口** | `optimize(objective_fn, bounds, minimize)` 统一签名，方便横向对比和扩展新算法 |
| **JSON 配置文件** | 人类可读、机器可解析，便于实验参数的版本管理和团队共享 |

### 后续迭代规划

- [ ] **v1.1** — 新增 DE（差分进化）和 GA（遗传算法）两种优化算法
- [ ] **v1.2** — 支持多目标优化（Pareto 前沿求解）
- [ ] **v1.3** — 添加并行评估支持，利用多核 CPU 加速大规模优化
- [ ] **v2.0** — 提供 Python API SDK，支持作为库被其他项目导入调用
- [ ] **v2.1** — 集成 CSV/JSON 数据管道，支持从文件直接加载训练数据

---

## 📦 打包与部署指南

### 从 PyPI 安装（推荐）

```bash
pip install swarm-oracle

# 安装后可直接使用命令行工具
swarm-oracle --version
swarm-oracle predict --mode numerical --algorithm pso --seed 42
```

### 从源码安装

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install .
```

### 开发模式安装

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install -e .
```

### 直接运行（无需安装）

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
python -m swarm_oracle.cli --help
```

---

## 🤝 贡献指南

我们欢迎并感谢所有形式的贡献！无论是提交 Bug 报告、改进文档还是贡献代码。

### 提交 Issue

- 使用 GitHub Issues 提交 Bug 报告或功能建议
- 提交 Bug 时请附上复现步骤、期望行为和实际行为
- 提交功能建议时请描述使用场景和预期效果

### 提交 Pull Request

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/your-feature-name`
3. 提交更改：`git commit -m 'feat: add your feature'`
4. 推送分支：`git push origin feature/your-feature-name`
5. 提交 Pull Request

### 代码规范

- 遵循 PEP 8 编码风格
- 所有新功能必须附带对应的单元测试
- 提交信息遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范

---

## 📄 开源协议

本项目基于 [MIT License](https://opensource.org/licenses/MIT) 开源。

```
MIT License

Copyright (c) 2024 SwarmOracle Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<a id="zh-tw"></a>

## 🎉 專案介紹

**SwarmOracle** 是一款基於群體智慧演算法的輕量級預測引擎，以純 Python 實作、**零外部依賴**為核心設計理念，為數值回歸、分類預測和趨勢分析提供開箱即用的 CLI 工具。

### 解決的痛點

- 傳統機器學習框架（如 scikit-learn、TensorFlow）體積龐大、依賴複雜，在資源受限環境或快速原型驗證中顯得過於笨重
- 群體智慧演算法的學術實作往往分散且缺乏統一的工程化封裝，難以直接用於實際專案
- 現有工具缺少對多種群體智慧演算法的橫向對比基準測試能力

### 差異化亮點

- **零依賴設計**：僅使用 Python 標準函式庫，無需 `pip install` 任何第三方套件，克隆即用
- **四演算法合一**：整合 PSO、ACO、FA、AFSA 四種經典群體智慧演算法，統一介面呼叫
- **三種預測模式**：涵蓋數值回歸、分類預測、趨勢分析三大場景
- **內建終端視覺化**：無需 matplotlib 等繪圖函式庫，直接在終端輸出散佈圖、長條圖和收斂曲線
- **78 個單元測試全部通過**：程式碼品質有保障，適合作為學習和二次開發的基座

---

## ✨ 核心特性

- 🧠 **四種群體智慧演算法**：PSO（粒子群最佳化）、ACO（蟻群最佳化）、FA（螢火蟲演算法）、AFSA（人工魚群演算法），涵蓋主流群體智慧最佳化方法
- 📊 **三種預測模式**：數值回歸（Numerical）、分類預測（Classification）、趨勢分析（Trend），滿足不同業務場景需求
- 🖥️ **終端視覺化引擎**：內建 ASCII 圖表渲染，支援散佈圖、長條圖、收斂曲線對比圖，**無需任何繪圖依賴**
- ⚡ **零外部依賴**：純 Python 標準函式庫實作，`git clone` 後直接執行，適合離線環境與嵌入式部署
- 🔬 **基準測試框架**：內建 Sphere、Rastrigin 等標準測試函數，支援多演算法多輪對比，一鍵產生效能報告
- ⚙️ **彈性的配置系統**：支援 JSON 設定檔匯出/匯入/校驗，可精細調校每種演算法的超參數
- 🧪 **完善的測試覆蓋**：78 個單元測試全部通過，保障演算法正確性與工程可靠性
- 📐 **統一介面設計**：所有演算法共享相同的 `optimize()` 介面簽名，切換演算法只需更改一個參數

---

## 🚀 快速開始

### 環境需求

- Python 3.8 或更高版本
- 無需安裝任何第三方依賴

### 安裝步驟

```bash
# 克隆倉庫
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
```

### 執行範例

```bash
# 查看幫助資訊
python -m swarm_oracle.cli --help

# 數值回歸預測（使用 PSO 演算法）
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# 分類預測
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# 趨勢分析
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# 執行基準測試
python -m swarm_oracle.cli benchmark --seed 42

# 視覺化所有演算法的收斂過程
python -m swarm_oracle.cli visualize --seed 42

# 查看目前配置
python -m swarm_oracle.cli config show
```

---

## 📖 詳細使用指南

### `predict` — 預測命令

`predict` 是 SwarmOracle 的核心命令，支援三種預測模式：

```bash
# 數值回歸：擬合 y = 2.5*x1 + 1.3*x2 + 0.5（內建演示資料）
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# 使用自訂 CSV 資料進行數值預測
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --data my_data.csv --seed 42

# 分類預測：二分類任務（內建演示資料）
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# 趨勢分析：時間序列趨勢預測
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# 開啟終端視覺化
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --visualize --seed 42
```

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--mode`, `-m` | 預測模式：`numerical` / `classification` / `trend` | `numerical` |
| `--algorithm`, `-a` | 演算法選擇：`pso` / `aco` / `fa` / `afsa` | `pso` |
| `--data`, `-d` | 資料檔案路徑（CSV/JSON），不指定則使用內建演示資料 | 無 |
| `--seed`, `-s` | 隨機種子，保證結果可重現 | 無 |
| `--config-file`, `-c` | JSON 設定檔路徑 | 無 |
| `--visualize`, `-v` | 啟用終端視覺化輸出 | 關閉 |

### `benchmark` — 基準測試命令

對比所有演算法在標準測試函數上的表現：

```bash
# 執行所有測試函數的基準測試（預設 3 輪）
python -m swarm_oracle.cli benchmark --seed 42

# 僅測試 Sphere 函數
python -m swarm_oracle.cli benchmark --function sphere --runs 5 --seed 42

# 僅測試 Rastrigin 函數，並開啟視覺化
python -m swarm_oracle.cli benchmark --function rastrigin --visualize --seed 42
```

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--function`, `-f` | 測試函數：`sphere` / `rastrigin` / `all` | `all` |
| `--runs`, `-r` | 每種演算法的執行輪數 | `3` |
| `--seed`, `-s` | 隨機種子 | 無 |
| `--config-file`, `-c` | JSON 設定檔路徑 | 無 |
| `--visualize`, `-v` | 啟用終端視覺化輸出 | 關閉 |

### `visualize` — 視覺化命令

在終端中渲染所有演算法的收斂曲線對比圖和長條圖：

```bash
# 視覺化所有演算法在 Sphere 函數上的最佳化過程
python -m swarm_oracle.cli visualize --seed 42
```

輸出包含：
- 每種演算法的獨立收斂曲線
- 四種演算法的對比收斂曲線
- 彙總表格
- 最佳適應度長條圖

### `config` — 配置管理命令

管理 SwarmOracle 的執行配置：

```bash
# 查看目前配置
python -m swarm_oracle.cli config show

# 匯出配置到 JSON 檔案
python -m swarm_oracle.cli config export --output my_config.json

# 校驗配置檔案是否合法
python -m swarm_oracle.cli config validate --config-file my_config.json
```

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `action` | 操作類型：`show` / `export` / `validate` | `show` |
| `--config-file`, `-c` | JSON 設定檔路徑 | 無 |
| `--output`, `-o` | 匯出檔案路徑（僅 export 模式） | `swarm_oracle_config.json` |

---

## 💡 設計思路與迭代規劃

### 技術選型原因

| 決策 | 原因 |
|------|------|
| **純 Python 標準函式庫** | 消除環境配置成本，實現真正的「克隆即用」，降低使用者上手門檻 |
| **CLI 優先設計** | 群體智慧演算法的典型使用場景是實驗和原型驗證，CLI 是最高效的互動方式 |
| **終端視覺化** | 避免 matplotlib 等重型依賴，在 SSH 遠端伺服器等無 GUI 環境中也能直觀查看結果 |
| **四種演算法統一介面** | `optimize(objective_fn, bounds, minimize)` 統一簽名，方便橫向對比和擴充新演算法 |
| **JSON 設定檔** | 人類可讀、機器可解析，便於實驗參數的版本管理和團隊共享 |

### 後續迭代規劃

- [ ] **v1.1** — 新增 DE（差分進化）和 GA（遺傳演算法）兩種最佳化演算法
- [ ] **v1.2** — 支援多目標最佳化（Pareto 前沿求解）
- [ ] **v1.3** — 新增平行評估支援，利用多核心 CPU 加速大規模最佳化
- [ ] **v2.0** — 提供 Python API SDK，支援作為函式庫被其他專案匯入呼叫
- [ ] **v2.1** — 整合 CSV/JSON 資料管線，支援從檔案直接載入訓練資料

---

## 📦 打包與部署指南

### 從 PyPI 安裝（推薦）

```bash
pip install swarm-oracle

# 安裝後可直接使用命令列工具
swarm-oracle --version
swarm-oracle predict --mode numerical --algorithm pso --seed 42
```

### 從原始碼安裝

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install .
```

### 開發模式安裝

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install -e .
```

### 直接執行（無需安裝）

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
python -m swarm_oracle.cli --help
```

---

## 🤝 貢獻指南

我們歡迎並感謝所有形式的貢獻！無論是提交 Bug 回報、改進文件還是貢獻程式碼。

### 提交 Issue

- 使用 GitHub Issues 提交 Bug 回報或功能建議
- 提交 Bug 時請附上重現步驟、期望行為和實際行為
- 提交功能建議時請描述使用場景和預期效果

### 提交 Pull Request

1. Fork 本倉庫
2. 建立特性分支：`git checkout -b feature/your-feature-name`
3. 提交變更：`git commit -m 'feat: add your feature'`
4. 推送分支：`git push origin feature/your-feature-name`
5. 提交 Pull Request

### 程式碼規範

- 遵循 PEP 8 編碼風格
- 所有新功能必須附帶對應的單元測試
- 提交資訊遵循 [Conventional Commits](https://www.conventionalcommits.org/) 規範

---

## 📄 開源協議

本專案基於 [MIT License](https://opensource.org/licenses/MIT) 開源。

```
MIT License

Copyright (c) 2024 SwarmOracle Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<a id="en"></a>

## 🎉 About the Project

**SwarmOracle** is a lightweight prediction engine powered by swarm intelligence algorithms. Built with a pure Python, **zero-dependency** design philosophy, it provides an out-of-the-box CLI tool for numerical regression, classification, and trend analysis.

### Problems We Solve

- Traditional ML frameworks (scikit-learn, TensorFlow) are heavy and dependency-laden, making them overkill for resource-constrained environments or rapid prototyping
- Academic implementations of swarm intelligence algorithms are scattered and lack unified engineering abstractions, making them hard to integrate into real projects
- Existing tools lack the ability to benchmark multiple swarm intelligence algorithms side by side

### What Makes Us Different

- **Zero dependencies**: Uses only the Python standard library -- no `pip install` required, just clone and run
- **Four algorithms in one**: Integrates PSO, ACO, FA, and AFSA with a unified calling interface
- **Three prediction modes**: Covers numerical regression, classification, and trend analysis
- **Built-in terminal visualization**: Renders scatter plots, bar charts, and convergence curves directly in the terminal without matplotlib
- **78 unit tests passing**: Production-quality code suitable for learning and further development

---

## ✨ Core Features

- 🧠 **Four swarm intelligence algorithms**: PSO (Particle Swarm Optimization), ACO (Ant Colony Optimization), FA (Firefly Algorithm), AFSA (Artificial Fish Swarm Algorithm) -- covering the mainstream swarm intelligence optimization landscape
- 📊 **Three prediction modes**: Numerical regression, classification, and trend analysis to address diverse use cases
- 🖥️ **Terminal visualization engine**: Built-in ASCII chart rendering with scatter plots, bar charts, and multi-algorithm convergence comparisons -- **no plotting dependencies required**
- ⚡ **Zero external dependencies**: Pure Python standard library implementation. Clone and run -- ideal for offline environments and embedded deployments
- 🔬 **Benchmarking framework**: Built-in standard test functions (Sphere, Rastrigin) with multi-algorithm, multi-run comparison and one-click performance reports
- ⚙️ **Flexible configuration system**: JSON config file export/import/validation with fine-grained hyperparameter tuning for each algorithm
- 🧪 **Comprehensive test coverage**: 78 unit tests all passing, ensuring algorithm correctness and engineering reliability
- 📐 **Unified interface design**: All algorithms share the same `optimize()` signature -- switching algorithms requires changing just one parameter

---

## 🚀 Quick Start

### Requirements

- Python 3.8 or higher
- No third-party dependencies needed

### Installation

```bash
# Clone the repository
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
```

### Run Examples

```bash
# Show help information
python -m swarm_oracle.cli --help

# Numerical regression prediction (using PSO)
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# Classification prediction
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# Trend analysis
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# Run benchmarks
python -m swarm_oracle.cli benchmark --seed 42

# Visualize convergence of all algorithms
python -m swarm_oracle.cli visualize --seed 42

# Show current configuration
python -m swarm_oracle.cli config show
```

---

## 📖 Detailed Usage Guide

### `predict` -- Prediction Command

The `predict` command is the core of SwarmOracle, supporting three prediction modes:

```bash
# Numerical regression: fitting y = 2.5*x1 + 1.3*x2 + 0.5 (built-in demo data)
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --seed 42

# Numerical prediction with custom CSV data
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --data my_data.csv --seed 42

# Classification: binary classification task (built-in demo data)
python -m swarm_oracle.cli predict --mode classification --algorithm aco --seed 42

# Trend analysis: time series trend prediction
python -m swarm_oracle.cli predict --mode trend --algorithm fa --seed 42

# Enable terminal visualization
python -m swarm_oracle.cli predict --mode numerical --algorithm pso --visualize --seed 42
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--mode`, `-m` | Prediction mode: `numerical` / `classification` / `trend` | `numerical` |
| `--algorithm`, `-a` | Algorithm: `pso` / `aco` / `fa` / `afsa` | `pso` |
| `--data`, `-d` | Path to data file (CSV/JSON); uses built-in demo data if not specified | None |
| `--seed`, `-s` | Random seed for reproducibility | None |
| `--config-file`, `-c` | Path to JSON configuration file | None |
| `--visualize`, `-v` | Enable terminal visualization output | Off |

### `benchmark` -- Benchmark Command

Compare the performance of all algorithms on standard test functions:

```bash
# Run benchmarks on all test functions (default 3 runs)
python -m swarm_oracle.cli benchmark --seed 42

# Test only the Sphere function
python -m swarm_oracle.cli benchmark --function sphere --runs 5 --seed 42

# Test only the Rastrigin function with visualization
python -m swarm_oracle.cli benchmark --function rastrigin --visualize --seed 42
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--function`, `-f` | Test function: `sphere` / `rastrigin` / `all` | `all` |
| `--runs`, `-r` | Number of runs per algorithm | `3` |
| `--seed`, `-s` | Random seed | None |
| `--config-file`, `-c` | Path to JSON configuration file | None |
| `--visualize`, `-v` | Enable terminal visualization output | Off |

### `visualize` -- Visualization Command

Render convergence curves and bar charts for all algorithms directly in the terminal:

```bash
# Visualize the optimization process of all algorithms on the Sphere function
python -m swarm_oracle.cli visualize --seed 42
```

Output includes:
- Individual convergence curves for each algorithm
- Multi-algorithm convergence comparison
- Summary table
- Best fitness bar chart

### `config` -- Configuration Management Command

Manage SwarmOracle runtime configuration:

```bash
# Show current configuration
python -m swarm_oracle.cli config show

# Export configuration to a JSON file
python -m swarm_oracle.cli config export --output my_config.json

# Validate a configuration file
python -m swarm_oracle.cli config validate --config-file my_config.json
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `action` | Action type: `show` / `export` / `validate` | `show` |
| `--config-file`, `-c` | Path to JSON configuration file | None |
| `--output`, `-o` | Output file path (export mode only) | `swarm_oracle_config.json` |

---

## 💡 Design Philosophy & Roadmap

### Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **Pure Python standard library** | Eliminates environment setup costs, enables true "clone and run", and lowers the barrier to entry |
| **CLI-first design** | Swarm intelligence algorithms are typically used in experiments and prototyping; CLI is the most efficient interaction model |
| **Terminal visualization** | Avoids heavy dependencies like matplotlib; enables intuitive result viewing in headless environments (SSH, CI/CD) |
| **Unified algorithm interface** | `optimize(objective_fn, bounds, minimize)` signature across all algorithms enables easy comparison and extension |
| **JSON configuration files** | Human-readable and machine-parseable, facilitating version-controlled experiment parameters and team collaboration |

### Roadmap

- [ ] **v1.1** -- Add DE (Differential Evolution) and GA (Genetic Algorithm) optimization algorithms
- [ ] **v1.2** -- Support multi-objective optimization (Pareto front solving)
- [ ] **v1.3** -- Add parallel evaluation support leveraging multi-core CPUs for large-scale optimization
- [ ] **v2.0** -- Provide a Python API SDK for use as an importable library in other projects
- [ ] **v2.1** -- Integrate CSV/JSON data pipelines for direct training data loading from files

---

## 📦 Packaging & Deployment Guide

### Install from PyPI (Recommended)

```bash
pip install swarm-oracle

# Use the CLI tool directly after installation
swarm-oracle --version
swarm-oracle predict --mode numerical --algorithm pso --seed 42
```

### Install from Source

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install .
```

### Development Mode Install

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
pip install -e .
```

### Run Directly (No Installation Required)

```bash
git clone https://github.com/gitstq/SwarmOracle.git
cd SwarmOracle
python -m swarm_oracle.cli --help
```

---

## 🤝 Contributing Guide

We welcome and appreciate contributions of all kinds -- whether it's bug reports, documentation improvements, or code contributions.

### Submitting Issues

- Use GitHub Issues to submit bug reports or feature requests
- When reporting bugs, please include reproduction steps, expected behavior, and actual behavior
- When requesting features, please describe the use case and expected outcome

### Submitting Pull Requests

1. Fork this repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m 'feat: add your feature'`
4. Push the branch: `git push origin feature/your-feature-name`
5. Submit a Pull Request

### Code Standards

- Follow PEP 8 coding style
- All new features must include corresponding unit tests
- Commit messages should follow the [Conventional Commits](https://www.conventionalcommits.org/) specification

---

## 📄 License

This project is open-sourced under the [MIT License](https://opensource.org/licenses/MIT).

```
MIT License

Copyright (c) 2024 SwarmOracle Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
