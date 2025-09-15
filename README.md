# 第一届 CCF 智算网络挑战赛（集合通信）

本仓库为英伟达赛道“再吃一颗苹果”赛队的解决方案。

- `docs`中包括本次赛题的文档。
- `patch`中为需要对`msccl-tools`库进行的修改。
- `slides`中为我们队的决赛答辩slides，其中对我们的解决方案进行了阐述。
- `src`中为生成xml的源代码。
- `xmls`中为上榜的最终代码。

## 复现指南

克隆当前仓库并进入：

```bash
git clone https://github.com/MineQihang/ACNC2025-public.git
cd ACNC2025-public
```

下载[msccl-tools](https://github.com/Azure/msccl-tools)源码：

```bash
git clone https://github.com/Azure/msccl-tools.git
```

将patch拷贝到里面并应用：

```bash
cp patch/msccl-tools.patch msccl-tools/msccl-tools.patch
cd msccl-tools
patch -p1 < msccl-tools.patch 
```

> patch主要是让msccl-tools具有合并相同send-recv-channel tuple thread block的功能。

安装msccl-tools：

```bash
pip install .
```

在完成上述步骤后，msccl-tools及其补丁就安装好了，下面是复现的指令：

> *注：由于MSCCL-tools的问题，生成的tb内nop顺序可能发生变化，与`xmls`文件夹中的提交版有所不同。*

1. AllGather算子（小数据量，8M）

    ```bash
    cd src/allgather
    python allgather_8m.py > allgather_8m.xml
    ```

2. AllGather算子（中大数据量，512M/8G）

    ```bash
    cd src/allgather
    python allgather_512m.py > allgather_512m_8g.xml
    ```

3. AlltoAll算子

    ```bash
    cd src/alltoall
    python alltoall.py > alltoall.xml
    ```

4. AlltoAllv算子

    ```bash
    cd src/alltoallv
    python alltoallv.py > alltoallv.xml
    ```


## 方案阐述

请参见[我们的slides](./sildes/ACNC2025-再吃一颗苹果-决赛答辩.pptx)。

