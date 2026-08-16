# 开源方案调研

本仓库的核心代码为独立实现，没有复制下列项目源码。

## MorsEar

- 论文：https://doi.org/10.1145/3772318.3791436
- 方法：Morse-aware edit channel、前缀树 Beam Search、字符/单词 N-gram。
- 论文给出的实现链接在本项目调研时返回 404，因此这里只复现公开描述的算法思想。

## SymSpell

- 仓库：https://github.com/wolfgarbe/SymSpell
- 许可证：MIT。
- 用途：对称删除索引、单词候选生成、空格和复合词纠错思路。

## KenLM

- 仓库：https://github.com/kpu/kenlm
- 许可证：LGPL-2.1 / GPL-3.0 等组合。
- 用途：可选的生产级 N-gram 评分后端。本仓库不捆绑 KenLM。

## GECToR

- 仓库：https://github.com/grammarly/gector
- 许可证：Apache-2.0。
- 用途：可选的最终英文语法修正器；不参与底层摩斯候选生成。

## JamSpell 与 NeuSpell

- JamSpell：https://github.com/bakwc/JamSpell （MIT）
- NeuSpell：https://github.com/neuspell/neuspell （MIT）
- 两者可作为对照基线，但不直接表达每个摩斯位置的候选图。
