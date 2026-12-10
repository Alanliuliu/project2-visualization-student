# Project 2 · Classifier visualization

用 Matplotlib 呈现已拟合分类器在 Iris 数据集上的行为：二维预测区域、逐类概率图、
三维决策平面、三维概率视图，以及一个基于保存状态的边界重放扩展。

模型训练与数据划分由课程提供的 `main.py` 完成；本仓库实现的是绘图部分（`tasks.py`）
与扩展脚本（`make_replay.py`）。

---

## 1. 功能概览

| 任务 | 内容 | 对应输出 |
|---|---|---|
| Task #1 | 逻辑回归与随机森林的二维决策区域 | `logistic_regions.png` / `forest_regions.png` |
| Task #1 | 两个分类器的逐类概率图（公共 0–1 标度） | `logistic_probabilities.png` / `forest_probabilities.png` |
| Task #2 | 二分类模型 `P(virginica) = 0.5` 的三维决策平面 | `boundary_3d.png` |
| Task #3 | 三特征空间中的 `P(virginica)` 探针视图 | `probability_3d.png` |
| Task #4 | 保存状态的分类边界重放（扩展） | `learning_replay.gif` / `learning_snapshots.png` / `learning_accuracy.png` |

---

## 2. 环境要求

- Python 3.9 或更高
- 依赖：`numpy`、`matplotlib`、`scikit-learn`、`pillow`

`requirements.txt` 内容如下，若文件缺失可自行重建：

```
numpy
matplotlib
scikit-learn
pillow
```

`main.py` 内部设置了 `matplotlib.use("Agg")`，不需要图形界面，可在无显示器的环境运行。

---

## 3. 快速开始

### 3.1 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 3.2 生成六张核心图（Task #1–#3）

```bash
python main.py --completed
```

正常输出：

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions
SAVED logistic_probabilities
SAVED forest_regions
SAVED forest_probabilities
SAVED boundary_3d
SAVED probability_3d
Unfinished plotting calls: 0
```

`--completed` 会在仍有未实现的绘图函数时以退出码 1 结束，可用作自检：

```bash
# Linux / macOS
python main.py --completed && echo OK

# Windows cmd
python main.py --completed && echo OK
echo %ERRORLEVEL%        :: 期望 0
```

不带 `--completed` 时行为相同，但即使有未实现的函数也返回 0。

### 3.3 生成 Task #4 扩展

```bash
python make_replay.py
```

正常输出：

```
history cols: ['epoch', 'train_accuracy', 'val_accuracy'] rows: 301
state 300 val accuracy: 0.9111  (expect 0.9111)
  epoch   0  val 26.7%
  epoch  15  val 68.9%
  epoch 300  val 91.1%
saved outputs/learning_replay.gif 31 frames
done
```

---

## 4. 目录结构

```
project2-visualization-student/
├── main.py                 # 数据准备、模型拟合、调用绘图（课程提供，未修改）
├── tasks.py                # 四个必需绘图函数 + 扩展钩子 draw_frame
├── make_replay.py          # Task #4 扩展驱动脚本
├── check.py                # 辅助脚本：打印准确率、混淆矩阵、误判样本（可选）
├── requirements.txt
├── data/
│   ├── learning_states.npz     # weights (301, 2, 3), biases (301, 3)
│   └── learning_history.csv    # 301 行：epoch, train_accuracy, val_accuracy
└── outputs/                # 运行后生成
    ├── logistic_regions.png
    ├── logistic_probabilities.png
    ├── forest_regions.png
    ├── forest_probabilities.png
    ├── boundary_3d.png
    ├── probability_3d.png
    ├── learning_replay.gif
    ├── learning_snapshots.png
    └── learning_accuracy.png
```

`outputs/` 不在 `.gitignore` 中，图片随仓库提交，便于直接查看结果。

---

## 5. 代码职责划分

- **`main.py`**（课程提供，未修改）
  加载 Iris、分层划分训练/验证集（105 / 45）、拟合逻辑回归与随机森林、
  构造 `160 × 120` 探针网格、调用 `tasks.py` 中的绘图函数并保存图片。

- **`tasks.py`**（本项目实现）
  只负责绘制，不拟合模型、不创建 figure、不调用 `plt.show()`。
  - `plot_regions`：二维预测区域 + 实测花朵
  - `plot_probabilities`：逐类概率面板，三块共用 0–1 标度
  - `plot_boundary_3d`：三维 0.5 决策平面
  - `plot_probability_3d`：三维概率探针视图
  - `draw_frame`：扩展钩子，单帧区域图，供动画逐帧调用

- **`make_replay.py`**（本项目实现）
  重建同一条数据管线，载入 `data/` 中的保存状态，逐帧调用 `draw_frame`
  生成 GIF，并绘制准确率曲线与三状态对比图。

---

## 6. 自检数字

跑完后可与课程讲义核对，四个数值应完全一致：

| 检查点 | 期望值 |
|---|---|
| `main.py` 打印的逻辑回归验证准确率 | 0.9111（41/45） |
| `main.py` 打印的随机森林验证准确率 | 0.9556（43/45） |
| `make_replay.py` 打印的 `state 300 val accuracy` | 0.9111 |
| `learning_history.csv` 的 epoch 0 / 15 / 300 | 26.7% / 68.9% / 91.1% |

三者一致说明绘图与重放沿用同一套划分与同一套 scaler。

---

## 7. 两个单位约定（重要）

本项目最容易出错的地方，修改代码前请先读这一节：

- **Task #1（二维）**
  模型在 `scaler.transform` 后的数据上拟合，但传给绘图函数的 `xx, yy, X`
  以及已算好的 `region` 都是**原始厘米**。因此 `plot_regions` 与
  `plot_probabilities` 内部**不做任何变换**。

- **Task #2 / #3（三维）**
  `model3` 以**原始厘米**直接拟合（`fit(X3, y3)`，没有 scaler）。
  因此 `plot_boundary_3d` 与 `plot_probability_3d` 内部**绝不能标准化输入**，
  否则决策平面会整体偏移。

- **Task #4（扩展）**
  保存状态 `weights[e]` / `biases[e]` 的输入是**标准化后的**花瓣量，
  所以重放图的横纵轴标注为 `standardized`，0 表示训练集均值。

---

## 8. Task #4 扩展说明

**所选问题**：预测区域如何随训练推进而变化。

**做法**：固定同一套划分（105 / 45）、同一个仅在训练划分上拟合的
`StandardScaler`、同一张 `160 × 120` 探针网格，仅将参数替换为每一帧的
`(W, b)`，不重新训练任何模型：

```python
pred = (grid @ W[e] + b[e]).argmax(axis=1).reshape(shape)
```

**输出**：

- `learning_replay.gif` — 31 帧动画（`range(0, 301, 10)` 加末帧 300）
- `learning_snapshots.png` — epoch 0 / 15 / 300 三状态对比
- `learning_accuracy.png` — 301 个状态的训练与验证准确率曲线

**可验证的现象**：epoch 0 三类归属随机轮转（验证 26.7%，即三类问题的随机水平）；
最初十余个 epoch 内 setosa 率先被推到正确位置并基本固定；此后训练预算几乎全部
用于收窄 versicolor 与 virginica 之间的边界。验证曲线非单调，中途约 0.93，
末态回落到 0.911。

---

## 9. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `NotImplementedError: TODO A/B/C/D` | `tasks.py` 中对应函数未实现；`--completed` 会因此返回退出码 1 |
| `NameError: name 'P_XLABEL' is not defined` | 引用了模块级常量但未定义；本仓库版本全部内联字面量，不依赖常量 |
| `boundary_3d.png` 中的平面像被折弯 | 缺少 `ax.set_box_aspect(...)`，或未将超出数据范围的 `x_4` 置为 `NaN` |
| `probability_3d.png` 颜色条不是 0–1 | 缺少 `vmin=0, vmax=1`；本实现使用 `Normalize(0, 1)` 固定标度 |
| 取概率时 `IndexError` | 该二分类模型 `classes_ = [1, 2]`，virginica 在第 1 列；用 `list(model.classes_).index(2)` 计算列号 |
| 重放图与 `logistic_regions.png` 不一致 | `grid` 必须用**训练划分**拟合的 scaler 标准化；轴标签应标注 `standardized` |
| 中文标签显示为方块 | 指定中文字体，例如 `plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]` |
| 图片重叠或控件被裁掉 | `main.py` 已对二维图使用 `layout="constrained"`；自定义图请改用 `bbox_inches="tight"` |

---

## 10. 实验报告

报告正文（LaTeX 源码、`figs/`、编译后的 PDF）位于 `report/` 目录，
包含六张核心图与扩展图的引用、以及 `Discussion` 中的分析。

编译命令（需 XeLaTeX）：

```bash
cd report
xelatex main.tex
xelatex main.tex
```

---

## 11. 参考资料

- 课程讲义：Task-1（slides 15–21）、Task-2（22–24）、Task-3（25）、Task-4（27–29）
- Iris 数据集：随 `scikit-learn` 提供，`sklearn.datasets.load_iris`
- Matplotlib：`contourf` / `contour` / `plot_surface` / `animation.PillowWriter`
