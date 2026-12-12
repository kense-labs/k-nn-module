# 层与参数注册接口草案

建议导入名为 `nn_module`。以下为讨论用伪签名，未承诺 K ABI。

```text
register_parameter(input, options) -> Result
module_diagnostic(error) -> Diagnostic
```

| 契约 | 含义 |
| --- | --- |
| 输入 | 张量与网络参数，首个夹具使用「为层与参数注册构造最小有效张量与网络参数，调用 register_parameter。对照组覆盖小矩阵和可手算的单层网络」 |
| 成功 | 返回前向值或梯度，可按[验收用例](ACCEPTANCE.md)复核 |
| 失败 | 保留错误分类和出错上下文。参数维度不一致时拒绝执行 |
| 生命周期 | 调用方持有输入。跨调用保存的数据须显式复制或转移所有权 |
