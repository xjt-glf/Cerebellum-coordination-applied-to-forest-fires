# v5 有限时域奖励

高层窗口数 `K=30`，每窗 20 个物理步，终点为 600 步真实 terminal。

训练诊断集的 H3 平均最终过火为：

- 3 机：517.5
- 4 机：527.375
- 5 机：515.5
- 6 机：442.875

冻结公共尺度为四者均值 `S_B=500.8125`，不使用开发集或测试集拟合。

主目标：

```text
r_fire,k = -(B_(k+1) - B_k) / 500.8125
```

约束近似：

```text
c_comm,k = (1 - C_k) / 30
c_deplete,k = D_(k+1) - D_k
r_k = r_fire,k - 0.1*c_comm,k - 0.1*c_deplete,k
```

本轮使用预注册小固定系数，不声称是收敛的拉格朗日优化。原因是四小时预算不足以
可靠估计逐机数乘子动态；验收仍直接检查 H3 覆盖减 3 个百分点和耗尽加 0.1。

可选势函数：

```text
Phi = 0.5 * shared_unknown_fraction + 0.5 * mean_uav_person_sync_age
r_shape,k = beta * (Phi_(k+1) - Phi_k)
```

主分支 `beta=0.05`，no-shaping 分支 `beta=0`。终点强制 `Phi_K=0`。
契约测试验证整局塑形和等于 `-beta*Phi_0`，并验证火势奖励和等于
`-(B_K-B_0)/S_B`。

新奖励使用 `gamma=1`、GAE lambda 0.95，terminal 不 bootstrap。旧奖励分支保留
原实现，仅用于“新状态 + 旧奖励”的开发归因。
