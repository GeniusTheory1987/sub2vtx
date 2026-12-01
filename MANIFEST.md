# Deployed snapshot — sub2api Vertex facade

- 部署端点：http://8.216.20.182:8317/
- 运行版本：`0.2.22-custom.1-vertex.10`
- 服务器二进制：`/opt/sub2api/sub2api`
  - sha256：`1f4ca17540c6bdc2ca9132cec7dbd566d50aa48d010f224648c49bce2344db05`
  - 与本地构建产物 `/tmp/sub2api-vertex10` 哈希一致，证明本目录源码就是生成该二进制的代码。
- 源码基线：`2ed0e4a69`（tag `v0.2.22-custom.1`）
- 本目录分支：`deployed-vertex.10`
- 说明：服务器只保存编译后的二进制，没有源码。本目录源码由生成该二进制的工作区还原，并用二进制哈希验证对应关系。
- 未包含：GitHub `origin/sub2api-custom` 当前 `8867bca3`（比基线多 340 个提交）；本快照不是远端最新代码。
- 变更清单：9 个文件，完整 diff 见 `vertex-deployed.patch`。
