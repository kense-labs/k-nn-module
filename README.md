# k-nn-module

K1701 · 层与参数注册 · **实验性实现** · [MIT](LICENSE) · [生态目录](https://github.com/kense-labs/kense/tree/main/ecosystem)

1–16 输入和输出的单层 f64 仿射变换，成组注册行主序权重与偏置，前向、向量雅可比积和小端 KNN1 参数保存恢复。仅单样本，不提供优化器或自动微分，文件无校验和。

## 使用与验证

在消费项目运行 `k add kense-labs/k-nn-module` 和 `k lock`，然后在源码中使用 `import nn_module;`。

[实现](nn_module.k) · [端到端示例](tests/e2e.k) · [验证记录与反例](verification/README.md)

~~~sh
k install --locked --offline
k test --locked --offline
k verify
k build --locked --offline
~~~

输入与输出维度各 0–3、权重长度 0–9、偏置长度 0–4。按形状约束和常数参数闭式结果验证注册、前向与失败保留。端到端用中心差分核对全部八个权重、偏置和输入方向，检查文件往返和截断。

[设计](DESIGN.md)、[接口草案](API.md)和[验收规划](ACCEPTANCE.md)保留立项时的约定。已验证边界以当前证据为准。
