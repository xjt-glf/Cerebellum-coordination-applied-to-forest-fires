# 实验记录与复现

[2026-12-03 论文快照](../paper_experiments/archives/2026-12-03_100seeds_paper.zip)集中保存最新 100 个种子的四种方法、逐步轨迹和用于拟合验证器的反事实分叉。[论文主表与口径](../paper_experiments/front40_validator_v1/README.md)可直接阅读。

此目录保留仓库中其他实验所用的签发指令、逐步与逐局记录、训练输入和诊断数据。包括历史对照、失败候选和负结果。为减少版本库中的小文件，分卷按原相对路径存储，运行依赖原始轨迹的审计或实验脚本前，在全新检出的仓库根目录执行：

```sh
(cd data/experiment_evidence && shasum -a 256 -c SHA256SUMS)
for pack in data/experiment_evidence/*.tar.gz; do
  tar -xzf "$pack"
done
```

`gate` 对应冻结请求门控的训练和对照，`verifier` 对应早期回令验证，`refinement` 对应后续验证器实验及规划复核，`research` 保存此前的规划、训练及开发对照。归档内的目录链接使用仓库内的相对路径。正式表格、图、协议、模型权重和代码直接随仓库提供。

已完成任务的工位租约、空活动标记、取消且没有签发指令的启动目录、文档差异预览及部分已被观测和指标替代的旧进程恢复快照仅留在原工作区。旧版 11 月 11 日训练用到的序列化环境快照可使用 `workspace_snapshot/experiments/command_validator/collect_revision.py` 重新生成。
