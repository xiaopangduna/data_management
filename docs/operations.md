# FiftyOne 和 CVAT 运维

## 启动、备份和恢复 FiftyOne

```bash
# Step 1 : 启动数据库 mongod

# 查看是否有已经启动的数据库
pgrep -a mongod
# 启动数据库 port = 27017
.venv/lib/python3.12/site-packages/fiftyone/db/bin/mongod   --dbpath "$HOME/.fiftyone/var/lib/mongo"   --logpath "$HOME/.fiftyone/var/lib/mongo/log/mongo.log"   --port 27017  --nounixsocket   --fork
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017

# Step 2 : 启动fiftyone
# (注:fiftyone会自动启动数据库，但是一般还是手动启动数据库更好，避免修改的数据库和连接的数据库不一致)
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
cd data_management
uv sync   # Python >= 3.12
# 查看数据库中存在的 数据集名称
uv run fiftyone datasets list
# 本地启动fiftyone
uv run fiftyone app launch <dataset>
# 本地启动fiftyone并开放端口
uv run fiftyone app launch BBM08S_head --address 0.0.0.0 --port 5151

# Step 3 : 备份数据库（需先启动数据库）
# 安装 mongodump 备份数据库的工具
cd /tmp
curl -fL -o mongodb-database-tools.deb \
  https://fastdl.mongodb.org/tools/db/mongodb-database-tools-ubuntu2404-x86_64-100.18.0.deb
sudo apt install -y ./mongodb-database-tools.deb
mongodump --version
# mongodump 备份数据库
# 先关掉正在看 patches 的 App，再删非持久临时库（fo.list_datasets 列不出来）
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
uv run python -c "import fiftyone as fo; fo.delete_non_persistent_datasets(verbose=True)"
mkdir -p /home/huangwenhua/project/backup/fiftyone/
mongodump --uri="$FIFTYONE_DATABASE_URI" --db=fiftyone --gzip --archive="/home/huangwenhua/project/backup/fiftyone/fiftyone_$(date +%Y%m%d).archive.gz"

# Step 4 : 恢复数据库（需先启动数据库，--drop 会先删除归档中对应的目标集合）
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
mongorestore   --uri="mongodb://127.0.0.1:27017"   --gzip   --archive="$HOME/project/backup/fiftyone/fiftyone_20260916.archive.gz"
mongorestore   --uri="mongodb://127.0.0.1:27017"   --gzip   --archive="$HOME/project/backup/fiftyone/fiftyone_20260924.archive.gz" --drop --verbose 2>&1 | tee restore.log
```

# FiftyOne 与 CVAT

页面：http://192.168.101.118:8080  http://localhost:8080。`cvat_server`、`cvat_ui`、`traefik`、`nuclio` 和检测函数都是 `restart=always`。机器重启后只要 Docker 会自启，不用再拉。执行过 `docker compose down` 才需要下面的启动命令。

## 启动 CVAT

在 `src/cvat` 里执行。`.env` 里的 `CVAT_HOST` 必须是浏览器地址里的主机名，否则用 IP 打开是 404。不要只跑 `docker compose up`，那样没有 Nuclio，主机名也会回到 `localhost`。

```bash
cd /home/huangwenhua/project/2026_09_baby_monitor_08S/src/cvat
# 在 .env 中设置 CVAT_HOST=192.168.101.118，保留其他配置
docker compose -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml up -d
```

## 连接

在 `data_management` 里执行，不要在 `src/cvat` 里跑。

```bash
export FIFTYONE_CVAT_URL='http://192.168.101.118:8080'
export FIFTYONE_CVAT_USERNAME='...'
export FIFTYONE_CVAT_PASSWORD='...'
```

## 预标注

打开每个任务，选 **Actions → Automatic annotation**，模型选 **Head v009**。函数挂载目录 `/home/huangwenhua/project/cavt_model`，当前读取 `20261106_head_v008_v8n/weights/best.pt`，输出 `head-age_0` 和 `head-age_2`。换权重时覆盖这个文件，然后执行 `docker restart nuclio-nuclio-pth-head-v009`。阈值用 **0.25**。任务里只有标签 `head` 时，两个类别都只能映射到 `head`，年龄会丢掉；要保留年龄，项目里先加上这两个标签再做对应。勾选 **Clean old annotations** 会清掉刚从 FiftyOne 传上去的框。

**Region of interest** 留空表示整张图都检测。填了 `x`、`y`、`width`、`height` 就只检测这块像素区域。这一批图的宽高必须相同，区域也必须落在每一张图里。

## FiftyOne App 筛选

### 筛选同时具有多个 Sample tag 的样本

1. 打开 [FiftyOne App](http://localhost:5151)，点击图片网格上方视图栏的 **+ Add stage**，选择 `MatchTags`。
2. 在 **tags** 中输入样本标签数组，例如 `["train", "big_face"]`，按回车确认。
3. 将 **bool** 设为 `True`，将 **all** 设为 `True`，每项按回车确认。

网格只显示同时带有 `train` 和 `big_face` 的样本。样本还可以带有其他标签。需要更多条件时，把标签名继续加到 **tags** 数组中。

### 按 Label tag 筛选标注框

左侧 **Label tags** 同时勾选两个框标签是「有其中一个即可」。要同时具备，用图片网格上方的视图栏：

1. 点视图栏右侧 **+**，输入 `FilterLabels` 并回车。
2. **field** 填 `ground_truth`，回车。
3. **filter** 粘贴 JSON（页面不接受 Python 的 `F(...)`），回车：

```json
{"$setIsSubset": [["err_attr_eye_open"], "$$this.tags"]}
```

4. **only_matches** 保持 `True`，**trajectories** 保持 `False`，各回车一次。

网格只留下带 `err_attr_eye_open` 的框。年龄、眼镜换成 `err_attr_age`、`err_attr_has_glasses`。要同时具备多个标签，把它们都放进这个数组。左上角视图下拉里的 **Save current filters as view** 可保存；视图栏右侧清空按钮回到完整数据集。
