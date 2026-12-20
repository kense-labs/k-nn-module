# k-nn-module

K1701 · 层与参数注册 · **v0.2.0** · K `>=0.8.5` · [MIT](LICENSE) · [生态目录](https://github.com/kense-labs/kense/tree/main/ecosystem)

1–16 输入和输出的单层 f64 仿射变换，成组注册行主序权重与偏置，前向、向量雅可比积和小端 KNN1 参数保存恢复。仅单样本，不提供优化器或自动微分，文件无校验和。

## 架构与安装

公开接口与实现位于 [`nn_module.k`](nn_module.k)。

在消费项目运行以下命令安装并锁定兼容版本，随后在源码中 `import nn_module;`：

```sh
k add kense-labs/k-nn-module --version "^0.2.0"
k lock
k audit
```

## 本地验证与版本演进

[实现](nn_module.k) · [端到端测试](tests/e2e.k) · [形式化验证与反例](verification/README.md) · [变更日志](CHANGELOG.md)

```sh
k task ci
# 或分步执行：
k install --locked --offline
k test --locked --offline
k verify
k build --locked --offline
k publish --dry-run
```

验证域：输入与输出维度各 0–3、权重长度 0–9、偏置长度 0–4。按形状约束和常数参数闭式结果验证注册、前向与失败保留。端到端用中心差分核对全部八个权重、偏置和输入方向，检查文件往返和截断。

[设计](DESIGN.md)、[接口草案](API.md)与[验收规划](ACCEPTANCE.md)保留立项约定；版本演进遵循 [SemVer 2.0.0](https://github.com/kense-labs/kense/blob/main/ecosystem/VERSIONING.md)。
