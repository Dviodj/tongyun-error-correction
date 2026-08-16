# 通韵摩斯与英文联合纠错

这是一个独立于现有通韵 EEG–Morse 项目的纠错算法仓库。它保留原始输入，
只生成需要用户明确接受或忽略的建议，不会静默改写使用者的文字。

## 两层纠错

第一层是摩斯感知编辑通道：

- 点和划互换；
- 点划的插入、删除和转置；
- 两个字符被错误合并；
- 一个字符被错误拆开；
- 非法摩斯片段的 Top-K 候选字母。

第二层是英文联合搜索：

- 使用 SymSpell 思路的对称删除索引生成单词候选；
- 使用词频和可训练 N-gram 模型判断上下文；
- 在整个句子上运行 Beam Search；
- 联合考虑摩斯代价、单词编辑距离和英文语境，而不是先硬解码再纠错。

## 快速运行

核心实现只依赖 Python 标准库，要求 Python 3.10 或更高版本。

```powershell
python -m unittest discover -s tests -v
python examples\demo.py
```

也可以安装为本地包：

```powershell
python -m pip install -e .
```

## 最小调用

```python
from tongyun_correction import JointCorrectionEngine

engine = JointCorrectionEngine.from_corpus_file("data/default_corpus.txt")

result = engine.correct_morse(
    [
        ["....", ".", ".-..", ".-..", ".-"],
        [".--", "---", ".-.", ".-..", "-.."],
    ]
)

print(result.original_text)
print(result.suggestions[0].corrected_text)
```

输入第一行被确定性摩斯表解码为 `HELLA WORLD`，但第一层保留最后一个
字符的其他点划候选，第二层再结合词频与句子上下文建议 `HELLO WORLD`。

## 设计原则

- 原始摩斯、原始文本和修改位置必须保留；
- 所有建议都包含 `requires_confirmation=true`；
- 正确文本不应为了“更常见”而被随意改写；
- 无法形成可靠候选时返回原文，不伪造确定答案；
- 用户确认结果可用于学习个体化点划混淆代价；
- 生产部署前必须在独立测试集校准置信度。

架构和数据契约见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。开源方案调研与
许可证说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 当前边界

仓库内附带的语料只是离线演示用小语料，不是生产级英文语言模型。正式部署
建议接入较大的授权英语语料或可选 KenLM 适配器，并用真实通韵错误日志学习
摩斯编辑权重。
