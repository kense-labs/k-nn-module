# 有限域契约验证

- 实现提交 `60851fae4d63998c4eb90a3bf6deae15b1e72523`，工具 `k v0.4.1-65-gaa152f5 (runtime ad0b647c1a57)`
- [端到端程序](../tests/e2e.k) 通过。验证范围为1–16 输入和输出的单层 f64 仿射变换，成组注册行主序权重与偏置，前向、向量雅可比积和小端 KNN1 参数保存恢复。仅单样本，不提供优化器或自动微分，文件无校验和。
- [独立判据及枚举](model.k) 生成 800 个观察值，期望为真的有 9 个，为假的有 791 个。
- 输入边界为输入与输出维度各 0–3、权重长度 0–9、偏置长度 0–4。按形状约束和常数参数闭式结果验证注册、前向与失败保留。端到端用中心差分核对全部八个权重、偏置和输入方向，检查文件往返和截断。
- 契约文件 SHA-256 为 `a3e13e4458ef9b0ca8993d8f43c0583fb923f17dc7410b73cc8112256cf05c38`。

## 结果

```text
states: 1599 generated, 800 distinct, 0 left on queue, depth 2
actions (times enabled): Done=799 Evaluate=799
VERDICT: PASS
states: 1601 generated, 801 distinct, 0 left on queue, depth 2
actions (times enabled): Done=800 Evaluate=800
VERDICT: PASS
```

TLC 穷举前 N−1 和全部 N 个观察值。每个编号由 K 测试程序的循环确定。每行包含编号、独立预期、实际判定与后置条件。模型校验判定相符且后置条件成立。检查对象是实际 K 代码在有限域内的结果表，不覆盖未枚举输入、真实并发交错、编译器正确性或外部服务行为。

## 反例

在临时副本把 `b.len != outputs` 改为 `b.len < outputs` 后，第 257 号观察值出现反例。预期 0，实际 1，后置条件 0。模型中反转 Observed 判断也触发 ContractHolds 违规。原始源码未被更改。

## 复核

运行 `k run tests/e2e.k` 和 `k run verification/model.k`。正式复核使用 kense 主仓库的 [验证脚本](https://github.com/kense-labs/kense/blob/main/ecosystem/verify.py) 和 dmoka/skills 的 model-check-design 工具。
