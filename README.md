# Windows/CUDA 论文干净分支

本分支只保留当前论文实际参与编译的源码、当前 Windows/CUDA 正式实验图、正式参考文献和一个构建工作流。旧章节、旧实验图、历史绘图脚本和历史 workflow 不进入工作树；它们仍保留在原论文分支的 Git 历史中。

## 基准

- 论文来源基准：`thesis/windows-cuda-psro-v0.2`，清理时 HEAD 为 `51bed88313193a7bea976298fd1b97d7002a502e`。
- 代码/实验基准：`research/windows-cuda-psro-v0.2`，当前正式图与结果对应提交 `ed38cab490c18889af710afe52dec70768c5f4ce`。
- 当前干净论文分支：`thesis/windows-cuda-psro-clean-v0.1`。

## 本地编译（Windows CMD）

推荐使用完整 TeX Live；也可以使用能够自动安装缺失宏包的 MiKTeX。需要能找到 `xelatex`、`latexmk` 和 `biber`。

```bat
where xelatex
where latexmk
where biber
```

进入论文目录后编译：

```bat
cd thesis
latexmk -xelatex -interaction=nonstopmode -file-line-error main.tex
```

生成文件：

```text
thesis\main.pdf
```

清理中间文件：

```bat
latexmk -c
```

彻底清理（会同时删除本地 PDF）：

```bat
latexmk -C
```

## 目录

```text
thesis/
  main.tex
  radarthesis.cls
  thesis-info.tex
  frontmatter/        当前摘要、声明、符号表
  chapters/           当前第1--8章有效正文
  backmatter/         成果与致谢
  figures/            当前论文实际引用的 Windows/CUDA PDF 图
  *.bib               当前正式参考文献库
```

`thesis/PROVENANCE.md` 记录该干净分支与正式实验分支之间的对应关系。
