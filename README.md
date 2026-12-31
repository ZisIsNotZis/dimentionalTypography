# Dimensional Typography — 高维文字几何实验

两个字形的笛卡尔积升至四维，再降维到三维（或二维），观察原始笔画如何
融合、折叠、消失或重新出现。重建一个源码已丢失的旧实验，并以此系统探索
轮廓、区域、混合与非线性降维的不同几何。

## 快速开始

```bash
uv sync                 # 或直接用系统已装的 numpy/pillow/scipy/scikit-image
python -m dimensional_typography.lab_server --port 8765
# 打开 http://127.0.0.1:8765/
```

命令行（无需服务器）：

```bash
python -m dimensional_typography.cli build -a A -b B --geometry contour \
  --reduction pca --out results/cases/AB.obj
python -m dimensional_typography.cli batch --out results/contact_sheet_26x26.png
python scripts/run_experiments.py   # 精选案例 + 预览 + results/report.md
python -m unittest discover -s tests -v
```

t-SNE / Isomap 需 `scikit-learn`（`uv add scikit-learn`），其余核心只依赖
numpy、pillow、scipy、scikit-image。

## 数学要点

- 乘积 `A×B ⊂ R⁴` 的协方差为 block-diagonal（附 `|B|(|A|−1)/(|A||B|−1)` 等
  缩放因子），PCA 特征向量只活在各自的 2D 平面内；古典 MDS（欧氏）与 PCA
  等价。`tests/test_core.py` 对两点做了数值验证。
- 两个闭合轮廓之积是嵌入 R⁴ 的 2D 曲面（环面拓扑）。本实现先建立网格
  连通性再投影，孔洞/分量以独立环对保留，不做事后曲面重建。
- 区域×区域是 R⁴ 中的 4D 实体；3D 模式对投影点云体素化并取 marching
  cubes 外壳——近似投影实体，不是 4D 边界的逐面投影。
- A×B 与 B×A 等距，PCA 特征值相同；实际投影差异只来自符号/排序约定。

## 几何与降维

| 几何 | 含义 |
|---|---|
| contour | 轮廓环 × 轮廓环，网格乘积曲面 |
| region | 区域点云 → 3D 体素外壳 / 2D 密度 |
| hybrid | A 轮廓 × B 像素邻接网（乘积复形） |
| points | 区域 × 区域点云 |

降维：PCA、古典 MDS、和/差基、坐标轴、随机正交基、4D 坐标平面旋转、
t-SNE、Isomap；目标维度 2D / 3D；分辨率 16–64，轮廓重采样可调。

## 界面

左侧控制全部实验参数；中间并排原始字形、2D 融合密度与度量；三维画布
支持拖拽旋转、滚轮缩放、Shift+拖拽平移、实体/线框/点云切换与自动旋转。
导出 OBJ/STL/PLY/PNG/SVG；「26×26 联系表」快速浏览全部大写字母组合。

## 产物

`results/` 存放精选案例模型（OBJ + JSON 配置/度量）、无头预览 PNG、
26×26 联系表与自动生成的 `report.md`。交互探索产生的模型可直接从界面导出。
