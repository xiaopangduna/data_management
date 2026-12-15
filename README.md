# data_management

用 [FiftyOne](https://docs.voxel51.com) 管深度学习数据：图片留在原目录，路径 / tags / 检测框写入本机数据库（默认 `~/.fiftyone`）。

## 启动fiftyone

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

# Step 4 : 恢复数据库（需先启动数据库）
export FIFTYONE_DATABASE_URI=mongodb://127.0.0.1:27017
mongorestore   --uri="mongodb://127.0.0.1:27017"   --gzip   --archive="$HOME/project/backup/fiftyone/fiftyone_20260916.archive.gz"
mongorestore   --uri="mongodb://127.0.0.1:27017"   --gzip   --archive="$HOME/project/backup/fiftyone/fiftyone_20260924.archive.gz" --drop --verbose 2>&1 | tee restore.log

# 更新网站字段
uv run python -c "
import fiftyone as fo
ds = fo.load_dataset('public_data')
ds.add_dynamic_sample_fields()
ds.reload()
"
# tag更新字段
uv run python scripts/update_label_attributes_from_tags.py \
  --dataset public_data \
  --sample-tags lfwa \
  --classes head \
  --fields has_glasses \
  --fields has_hat \
  --fields sex \
  --fields race \
  --fields age \
  --fields bald \
  --fields eye_open \
  --dry-run
```

# FiftyOne 与 CVAT

页面：http://192.168.101.118:8080  http://localhost:8080。`cvat_server`、`cvat_ui`、`traefik`、`nuclio` 和检测函数都是 `restart=always`。机器重启后只要 Docker 会自启，不用再拉。执行过 `docker compose down` 才需要下面的启动命令。

## 启动 CVAT

在 `src/cvat` 里执行。`.env` 里的 `CVAT_HOST` 必须是浏览器地址里的主机名，否则用 IP 打开是 404。不要只跑 `docker compose up`，那样没有 Nuclio，主机名也会回到 `localhost`。

```bash
cd /home/huangwenhua/project/2026_09_baby_monitor_08S/src/cvat
printf 'CVAT_HOST=192.168.101.118\n' > .env
docker compose -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml up -d
```

## 连接

在 `data_management` 里执行，不要在 `src/cvat` 里跑。

```bash
export FIFTYONE_CVAT_URL='http://192.168.101.118:8080'
export FIFTYONE_CVAT_USERNAME='...'
export FIFTYONE_CVAT_PASSWORD='...'
```

## 框

按 sample tags 选出要改的图，把 `--labels` 里已有的框发到 CVAT。其它 label 留在库里，不上传。`kpt` 开头的框不走这里，用下面的关键点命令。CVAT 单次上传不能超过 1 GB，并且一个请求里每张图都会占一个打开的文件。脚本按文件大小和张数把这一批切成多个任务，每个任务控制在 800 MB、512 张以内。这些任务共用一个项目和一个 `--anno-key`。第一个任务的名字是 `--anno-key`，后面是 `<anno-key>_1`、`<anno-key>_2`。`--project-name` 默认等于 `--dataset`，项目里的 label 必须和 `--labels` 一致。`--anno-key` 不能重复，成功后样本会打上 `cvat_<anno-key>`。

```bash
uv run python scripts/export_cvat_detections.py \
  --dataset BBM08S_head \
  --sample-tags relabel \
  --anno-key cvat_head_261012 \
  --labels head \
  --dry-run
```

去掉 `--dry-run` 后才会上传。

## 预标注

打开每个任务，选 **Actions → Automatic annotation**，模型选 **Head v009**。函数挂载目录 `/home/huangwenhua/project/cavt_model`，当前读取 `20261106_head_v008_v8n/weights/best.pt`，输出 `head-age_0` 和 `head-age_2`。换权重时覆盖这个文件，然后执行 `docker restart nuclio-nuclio-pth-head-v009`。阈值用 **0.25**。任务里只有标签 `head` 时，两个类别都只能映射到 `head`，年龄会丢掉；要保留年龄，项目里先加上这两个标签再做对应。勾选 **Clean old annotations** 会清掉刚从 FiftyOne 传上去的框。

**Region of interest** 留空表示整张图都检测。填了 `x`、`y`、`width`、`height` 就只检测这块像素区域。这一批图的宽高必须相同，区域也必须落在每一张图里。

## 写回框

标完后用同一个 `--anno-key` 写回：只替换 `--labels`。已有框改位置，删掉的框删掉，新框加上。框有变化，或这次任务带上的字段（例如 `age`）变了，样本追加 `--sample-tags` 和 `changed`。同一 label 的框按位置互相配对，不按排序顺序硬比。有图像宽高时，每条边移动不超过 5 像素视为未改，用来忽略 CVAT 的像素取整。框的数量变了仍然算改过。不传 `--attributes` 时，配对上的框保留原来的字段和 label tags。配对上的框会保留原来的 `age_*` 这类 tag，方便下一步用字段覆盖。

```bash
uv run python scripts/update_cvat_detections.py \
  --dataset BBM08S_head \
  --anno-key cvat_head_261012 \
  --labels baby_head,adult_head \
  --sample-tags label_cvat_261012 \
  --dry-run
```

## 关键点

42 个关键点和它的框一起上传。`--label` 默认 `kpt_face`，也可以换成其它 `kpt` 开头的名字。CVAT 里骨架用这个名字，矩形用 `<标签>_box`，例如 `kpt_face` 和 `kpt_face_box`。拉回时矩形写回原来的框名。同一张脸的框和点配成一对：instance 相同，或这张图上各只有一个。配不上就整批停下。shape 和 track 都读。Track 按每一帧的关键帧展开，和同组的矩形配对。删掉框或整张骨架时，这一对从库里去掉。某一帧上 track 本身是 outside 时，这张图也没有这副骨架。少一个点仍占原来的下标。可见性用 0 未标注、1 遮挡、2 可见：未标注在 CVAT 里是 outside，遮挡是 occluded。42 点和 68 点不能混用，所以 `--keypoints-field`、`--skeleton-config`、`--project-name` 都要写上。42 点用 `keypoints`、`configs/face_keypoint_42.json`、`<数据集>_keypoints_42`。68 点用 `keypoints_68`、`configs/face_keypoint_68.json`、`<数据集>_keypoints_68`。两套点共用框 `kpt_face`，不要和框的项目混用。`--skeleton-config` 是点名对应 `[x, y]`，名字必须和库里的骨架一致。CVAT 把这张图缩放到拖出的矩形里。已经建好的项目沿用里面保存的模板。只有一个任务时，CVAT 里的名字是 `--anno-key`；多于一个时是 `<anno-key>_1`、`<anno-key>_2`。

```bash
uv run python scripts/export_cvat_keypoints.py \
  --dataset BBM08S_head \
  --sample-tags kpt_train \
  --anno-key cvat_kpt_42 \
  --keypoints-field keypoints \
  --project-name BBM08S_head_keypoints_42 \
  --skeleton-config configs/face_keypoint_42.json \
  --dry-run
```

```bash
uv run python scripts/export_cvat_keypoints.py \
  --dataset BBM08S_head \
  --sample-tags kpt68_train_copy \
  --anno-key cvat_kpt_68 \
  --keypoints-field keypoints_68 \
  --project-name BBM08S_head_keypoints_68 \
  --skeleton-config configs/face_keypoint_68.json \
  --dry-run
```

```bash
uv run python scripts/update_cvat_keypoints.py \
  --dataset BBM08S_head \
  --anno-key cvat_kpt_42 \
  --sample-tags kpt_cvat \
  --dry-run
```

## 年龄字段

框上的 `age_0` 这类 tag 不会随导出送进 CVAT。要让人在 CVAT 里改年龄，先把 tag 抄成字段，再用新的 `--project-name` 导出。旧项目里没有这个字段，不能复用。`--fields age` 只认 `age_<数字>`。恰好一个时写成整数。两个或更多时不写字段，框上加 `err_more_age`。一个都没有时不写字段，框上加 `err_miss_age`。样本在还有这类框 tag 时加上 `err`。原来的 `age_*` tag 留着。

```bash
uv run python scripts/update_label_attributes_from_tags.py \
  --dataset BBM08S_head \
  --sample-tags pred_v121_bad \
  --classes head \
  --fields age \
  --dry-run
```

```bash
uv run python scripts/export_cvat_detections.py \
  --dataset BBM08S_head \
  --sample-tags pred_v121_bad \
  --labels head \
  --attributes age=0,1,2 \
  --anno-key cvat_head_261013 \
  --project-name BBM08S_head_age \
  --dry-run
```

标完后用同一个 `--anno-key` 跑 `update_cvat_detections.py` 写回框。框变了或 `age` 变了都会打上 `changed`。

```bash
uv run python scripts/update_cvat_detections.py \
  --dataset BBM08S_head \
  --anno-key cvat_head_261013 \
  --labels head \
  --sample-tags label_cvat_261013 \
  --dry-run
```

再用字段覆盖 `age_*` tag，其它 tag 不动。`--sample-tags` 选出要处理的图，字段和原来的 tag 不一致时打上 `changed`。YOLO 导出读的是这些 tag。

```bash
uv run python scripts/update_tags_from_attributes.py \
  --dataset BBM08S_head \
  --sample-tags cvat_head_age_261013 \
  --classes head \
  --fields age:0-2 \
  --dry-run
```

## 删除框字段

删掉框上的属性字段（schema 和值一起去掉）。不写 `--classes` 时，所有类别的框都会丢掉这些字段。`--classes head` 只清 `head` 框上的值，schema 还在，其它类别的同名字段保留。先 `--dry-run`。

```bash
uv run python scripts/delete_label_attributes.py \
  --dataset BBM08S_head \
  --fields eyeglasses,male,young \
  --dry-run

uv run python scripts/delete_label_attributes.py \
  --dataset BBM08S_head \
  --fields eyeglasses,male,young
```

只清 `head` 框、不动其它类别：

```bash
uv run python scripts/delete_label_attributes.py \
  --dataset BBM08S_head \
  --fields eyeglasses,male,young \
  --classes head
```

删完后关掉 FiftyOne App 再打开，侧边栏才会去掉这些字段。

# app用法

查看交集标签
打开 [http://localhost:5151](http://localhost:5151)
点顶部 + add stage
选 MatchTags
tags 填多个，例如 ["train", "big_face"]
把 all 设为 True
各脚本都支持 `--dry-run`：先看统计，确认后再去掉该参数正式写库。问题 CSV 在 `tmp/`。

  左侧 **Label tags** 同时勾选两个框标签是「有其中一个即可」。要同时具备，用图片网格上方的视图栏：

1. 点视图栏右侧 **+**，输入 `FilterLabels` 并回车。
2. **field** 填 `ground_truth`，回车。
3. **filter** 粘贴 JSON（页面不接受 Python 的 `F(...)`），回车：

```json
{"$setIsSubset": [["err_attr_eye_open"], "$$this.tags"]}
```

4. **only_matches** 保持 `True`，**trajectories** 保持 `False`，各回车一次。

网格只留下带 `err_attr_eye_open` 的框。年龄、眼镜换成 `err_attr_age`、`err_attr_has_glasses`。要同时具备多个标签，把它们都放进这个数组。左上角视图下拉里的 **Save current filters as view** 可保存；视图栏右侧清空按钮回到完整数据集。

## 测试

```bash
uv run pytest -m "not cli"   # 单测（不跑完整 CLI）
uv run pytest -m cli         # CLI 集成测试（需要本地数据集）

uv run scripts/yolo_dir_to_box_crop_csv.py --data-root /home/huangwenhua/project/dataset/eye/v301_eye
```

## 流程

```
图片门禁 → 导入图片 → 去重 → 导出 YOLO 训练
```

新图走 `import_images.py`，入库时写入 `sha256`、`phash`、`metadata`。

### 图片门禁

任何新图先过图片门禁，再把 `new/` 交给 Step 1。不传 `--dataset` 时只检查文件夹自身：损坏 → `corrupt`，内容重复第 2+ 份 → `batch_dup`，其余 → `new`。`--hamming-max N` 再按 pHash 汉明距离做文件夹内近重复：按路径顺序走，与已经保留的图距离 ≤ N 的后到图 → `batch_near`，每组留最先遇到的一张（只和已保留图比，不做连通分量，避免一串渐变帧收成一张）。传入 `--dataset` 时再对照库做 `exact_dup` / `near_dup`；此时 `--hamming-max` 把库内 pHash 从完全相同放宽到距离 ≤ N。省略该参数时行为与以前相同。默认递归、输出打平 `{sha256}{ext}`、只 copy。默认只把 `new` 和 `corrupt` 拷进 `--out-dir`；`exact_dup`、`near_dup`、`batch_dup`、`batch_near` 仍写入 CSV，但不落盘。`--save-dupes` 才把这四种重复图一并拷贝。对照库时，库里的样本要已有 `sha256` 和 `phash`。

```bash
# 仅检查文件夹（不连库）
uv run python scripts/check_image_dupes.py \
  --images-dir /path/to/candidates \
  --out-dir /path/to/staging \
  --dry-run

# 文件夹内近重复：先看 new= 是否接近目标张数，再去掉 --dry-run
uv run python scripts/check_image_dupes.py \
  --images-dir /path/to/candidates \
  --out-dir /path/to/staging \
  --hamming-max 8 \
  --dry-run

# 对照 FiftyOne 库
uv run python scripts/check_image_dupes.py \
  --dataset BBM08S_head \
  --images-dir /path/to/candidates \
  --out-dir /path/to/staging \
  --dry-run
```

去掉 `--dry-run` 后落到 `--out-dir`。默认只有 `new/` 和 `corrupt/`；`--save-dupes` 额外写出重复目录：

```text
staging/
  new/         # Step 1：import_images --images-dir .../new
  corrupt/     # 截断/损坏图
  exact_dup/   # --save-dupes：与库内容完全重复
  near_dup/    # --save-dupes：仅 phash 命中，人工复核
  batch_dup/   # --save-dupes：候选目录内同内容的第 2+ 份
  batch_near/  # --save-dupes：与已保留图的 pHash 距离不超过 --hamming-max
```

默认递归扫描；`--no-recursive` 只扫当前层。可用 `--suffixes .jpg,.png` 收窄扩展名；`--no-rename-by-hash` 保留原文件名。`--save-dupes` 把重复图也拷进对应状态目录（默认不拷）。CSV：有库时 `tmp/check_image_dupes_<数据集>.csv`，无库时 `tmp/check_image_dupes_folder.csv`。

### Step 1：导入图片

库不存在则创建；已有 `filepath` 跳过。不拷贝图片。默认只扫当前层，`--recursive` 才进入子目录（不跟随目录软链接）。不写框。新样本同时写入 `sha256`、`phash`、`phash_algorithm`、`metadata`。某一项读失败仍入库，记在 CSV。`--dry-run` 不读这些字段。

```bash
uv run python scripts/import_images.py \
  --dataset BBM08S_head \
  --images-dir /path/to/staging/new \
  --sample-tags head,train \
  --dry-run
```

**已在库里的图补 YOLO 框**（图片目录和 txt 目录按文件名 stem 配对，再按 `sha256`、唯一 `phash` 对上样本）。不新建样本，不改路径和哈希。`--classes` 里的框和库里同一标签的框配对：IoU 不低于 0.5，或者较小的框至少 90% 落在较大的框里。对上的框只改成 txt 的位置，标签和属性留在这个框上；一个大框里包着多个小框时，每个小框都继承这个大框。对不上的 txt 框新建，对不上的库内框删除。其它标签保留。空 txt 清掉这些类，没有 txt 的样本不改。`--classes coco` 使用 COCO 80 类。多个 split 各跑一次。

```bash
uv run python scripts/update_yolo_labels.py \
  --dataset BBM08S_head \
  --images-dir /path/to/images/train \
  --label-dir /path/to/labels/train \
  --classes baby_head,adult_head \
  --sample-tags head,train
```

**CSV 框和整数字段**（如 LFWA 73 属性）：图片须已由 `import_images.py` 入库，并带有 `sha256`、`phash`、`metadata`。`path_img` 相对 CSV 所在目录。按文件 SHA-256 匹配，没有再按唯一 phash。框的 `label` 用该行 `class_name`；`--label` 可选，传入时覆盖。`class_id` 只校验（非负整数，同一 `class_name` 只能对应一个 id），不写入框。`attr_*` 写成框上的整数字段（去 `attr_`、小写、`-`→`_`、数字开头加 `n_`）。值可以是任意整数，不限于 0/1。`--attrs` 只更新列出的属性，可用 CSV 列名或写入后的字段名；不传则更新全部。`--attrs no_attr` 只更新框，不写属性，CSV 也可以没有 `attr_*` 列。

```bash
uv run python scripts/update_box_and_attrs_from_csv.py \
  --dataset face \
  --csv /path/to/train_73.csv \
  --attrs Male,Asian,White \
  --sample-tags lfwa_train \
  --dry-run
```

**YOLO 布局的 COCO**（`images/<split>/` 先 `import_images.py`，再对 `labels/<split>/` 跑 `update_yolo_labels.py --classes coco`）。每个 split 各跑一次。

### 补人脸关键点

图片已经在库里。先按图片 SHA-256 对应样本的 `sha256`。对不上的再按完全相同的 `phash` 对应。一个哈希对应多张样本，或这份 JSON 里多张图哈希相同，就跳过。不看文件名，不改路径，不新建样本。样本的 `sha256` 和 `phash` 由 `import_images.py` 写入。框追加为 `ground_truth` 里的 `kpt_face`：有 `face_box` 用它，没有则用 COCO `bbox` 保底。42 个点写入 `keypoints`，同一张脸共用一个 instance。已有的 `head`、`baby_face`、`baby_body` 保留。重跑只替换 `kpt_face` 和同名关键点。`--sample-tags` 加在这次写上标注的样本上，不覆盖原标签。train、val、test 各跑一次。外接矩形以后可以再改，只动 `kpt_face`。

68 点的 `coco_1015` 走另一个字段 `keypoints_68`，框仍是 `kpt_face`。这张图的另一套点里已经有 `kpt_face` 时，框保持不动，只补点。用名字已经改成 68 个的 `instance_*_68.json`。原始 69 个名字的 JSON 会被拒绝。点按坐标原样写入，68 到 42 的映射留在训练配置里。

```bash
uv run python scripts/update_face_keypoints.py \
  --dataset BBM08S_head \
  --image-dir /home/huangwenhua/project/dataset/tmp/train_0428_by/images \
  --json /home/huangwenhua/project/dataset/tmp/train_0428_by/instance_train.json \
  --sample-tags kpt_train \
  --dry-run
```

val、test 换成对应的 JSON 和 `kpt_val`、`kpt_test`。68 点同样各跑一次，JSON 换成 `instance_train_68.json` 这一类：

```bash
uv run python scripts/update_face_keypoints.py \
  --dataset BBM08S_head \
  --image-dir /home/huangwenhua/project/dataset/tmp/coco_1015/images \
  --json /home/huangwenhua/project/dataset/tmp/coco_1015/instance_train_68.json \
  --sample-tags kpt68_train \
  --dry-run
```

JSON 里有、库里没有的文件名写入 `tmp/update_face_keypoints_<数据集>.csv`。样本已有 `metadata` 且和 JSON 宽高不同时，绝对坐标若落在 `metadata` 范围内，按 `metadata` 换算；超出则跳过。

### Step 2：去重

不删磁盘文件。默认只打标；加 `--apply-deletes` 才从 FiftyOne 库删掉 drop 样本。

完全重复（同 `sha256`）：全员 `dup_repeat`，保留张 `dup_repeat_keep`（优先有图有框，其次框多、面积大、路径），其余 `dup_repeat_drop`。近重复（默认同 pHash，Hamming ≤ `--hamming-max`，默认 0）：全员 `dup_near`，保留张 `dup_near_keep`（同样优先有图有框），其余 `dup_near_drop`。`dup_repeat_drop` 不参与近重复聚类。分组字段：`dup_group` / `dup_of`。进一步近重可把 `--hamming-max` 调到 2 再复核。

```bash
uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head --dry-run
uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head
uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head --apply-deletes
# 可选：近似近重
# uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head --hamming-max 2 --dry-run
```

App 里用 `dup_repeat_drop` / `dup_near_drop` 复核，按 `dup_group` 分组。CSV：`tmp/dedup_<数据集>*.csv`。关键点导出默认排除 `dup_repeat_drop`、`dup_near_drop`。YOLO 导出不再排除，选图只看 `--sample-tags`。

### Step 3：导出 YOLO 训练

按 tag **并集**筛样本，写出一份目录。不再按去重 tag 排除样本，筛选在制作 sample tag 时完成。`--out-dir` 可以已有其它 split；本次 `--split` 对应的 `images/<split>` 和 `labels/<split>` 须为空或不存在。`dataset.yaml` 会合并已有 split。

```bash
uv run python scripts/export_yolo.py \
  --dataset BBM08S_head \
  --out-dir /path/to/BBM08S_head_yolo \
  --sample-tags train \
  --classes head-age_0

#导出v001数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v001_baby_head --split train_v001 --sample-tags train_v001 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v001_baby_head --split test_v002 --sample-tags test_v002 --classes head-age_0

#导出v002数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v002_baby_head_adult_head/ --split train --sample-tags train_v002 --classes baby_head,adult_head
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v002_baby_head_adult_head/ --split test --sample-tags test --classes baby_head,adult_head
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v002_baby_head_adult_head/ --split test_v002 --sample-tags test_v002 --classes baby_head,adult_head

#导出v003数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v003_baby_head/ --split train_v003 --sample-tags train_v003 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v003_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0


# 导出 v004 
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v004_baby_head/ --split train_v004 --sample-tags train_v004 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v004_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0

# 导出 v005
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v005_baby_head/ --split train_v005 --sample-tags train_v005 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v005_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0 --export-media copy

#导出v006数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v006_baby_head/ --split train_v006 --sample-tags train_v006 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v006_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0

#导出v007数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v007_baby_head/ --split train_v007 --sample-tags train_v007 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v007_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0

#导出v008数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v008_baby_head/ --split train_v008 --sample-tags train_v008 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v008_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0

#导出v009数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v009_baby_head/ --split train_v009 --sample-tags train_v009 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v009_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0

#导出v010数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v010_baby_head/ --split train_v010 --sample-tags train_v010 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v010_baby_head/ --split test_v002 --sample-tags test_v002 --classes head-age_0


# 导出v011
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v011_baby_head/ --split train_v011 --sample-tags train_v011 --classes head-age_0
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head/v011_baby_head/ --split test_v003 --sample-tags test_v003 --classes head-age_0


# 导出 v011
uv run python scripts/export_yolo.py   --dataset BBM08S_head   --out-dir /home/huangwenhua/project/dataset/head/v011_head_age   --split train_v011   --sample-tags train_v011   --classes head-age_0,head-age_1,head-age_2   --dry-run

uv run python scripts/export_yolo.py   --dataset BBM08S_head   --out-dir /home/huangwenhua/project/dataset/head/v011_head_age   --split train_v012   --sample-tags train_v012   --classes head-age_0,head-age_1,head-age_2,head-age_3

#导出v021数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head_body/v021_baby_head_body/ --split train_v003 --sample-tags train_v021 --classes head-age_0,baby_body
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/head_body/v021_baby_head_body/ --split test_v002 --sample-tags test_v002 --classes head-age_0,baby_body

#导出v301数据集
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/eye/v301_eye/ --split train_v301 --sample-tags train_v301 --classes head-eye_open_0,head-eye_open_1,head-eye_open_2

uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/eye/v301_eye/ --split test_v301 --sample-tags test_v301 --classes head-eye_open_0,head-eye_open_1,head-eye_open_2 --export-media copy

# 导出v302数据集

uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/eye/v302_eye/ --split train_v302 --sample-tags train_v302 --classes head-eye_open_0,head-eye_open_1,head-eye_open_2

uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/eye/v302_eye/ --split test_v302 --sample-tags test_v302 --classes head-eye_open_0,head-eye_open_1,head-eye_open_2 --export-media copy

# 导出v401 
uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/face/v401_face/ --split train_v401 --sample-tags train_v401 --classes head-face_frontal,head-face_side,head-face_head

# 导出v402

uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/face/v402_face/ --split train_v402 --sample-tags train_v402 --classes head-face_frontal,head-face_side,head-face_head

uv run scripts/export_yolo.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/face/v402_face/ --split test_v402 --sample-tags test_v402 --classes head-face_frontal,head-face_side,head-face_head --export-media copy

# 导出关键点
uv run python scripts/export_coco_keypoints.py --dataset BBM08S_head --out-dir /path/to/v001_face_42/train --split train --sample-tags kpt_train --keypoints-field keypoints --dry-run

uv run python scripts/export_coco_keypoints.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/face_keypoint/v001 --split train --sample-tags kpt_train --keypoints-field keypoints 

uv run python scripts/export_coco_keypoints.py --dataset BBM08S_head --out-dir /home/huangwenhua/project/dataset/face_keypoint/v001_68 --split train_68 --sample-tags kpt68_train --keypoints-field keypoints_68 

uv run scripts/export_box_and_attrs_to_csv.py --dataset public_data  --out-dir /home/xiaopangdun/project/deep_learning/src/train/tmp/dataset/head-atr --sample-tags lfwa_train --labels head --fields age:0-3,eye_open:0-2,has_glasses:0-2,has_hat:0-2,race:0-2,sex:0-2 

# 属性预测写回。不一致时按族打 err_attr_age、err_attr_eye_open 等，不写也不删除已有的 eval_err。只刷新本次 --attrs 覆盖的族。
uv run scripts/update_detection_pred_and_eval_tags_from_box_attr_prediction_csv.py \
  --dataset public_data \
  --csv /home/xiaopangdun/project/deep_learning/src/train/logs/face_attr_LFWA_4_age0-3_mobilenet_v3/version_7/public_data_lfwa_train_head_age0-3_eye_open0-2_has_glasses0-2_has_hat0-2_race0-2_sex0-2.csv \
  --attrs age_0,age_1,age_2,age_3,eye_open_0,eye_open_2,has_glasses_0,has_glasses_2,has_hat_0,has_hat_2,race_0,race_2,sex_0,sex_2 \
  --dry-run

```

默认软链原图。无框图保留为空 txt。`--label-field` 默认 `ground_truth`。`--split` 控制 `images/<split>` 和 `labels/<split>` 目录名，默认 `train`。

`--classes` 里带 `-` 的名字按第一个 `-` 切开：左边是框的类别，右边是这个框必须带有的 tag。`head-face_frontal` 只导出类别为 `head` 且 tag 含 `face_frontal` 的框；`head-age_0` 同样要求 tag `age_0`。没有该 tag 的框不导出，计入 `omitted_boxes`。一个框带有多个被点名的 tag 时不导出，只在摘要里计入 `multi_tag_boxes`。没有 `-` 的名字仍按类别名匹配。`head` 和 `head-age_0` 不能出现在同一次导出里。

图片和标注采用相同名称主体，例如 `baby_head__adult_head_000001.jpg/.txt`。
前缀取实际导出标注的类别，去重后按导出类别 ID 顺序排列（未指定 `--classes` 时按类别名排序），最多 6 个类别，超出追加 `__more`；无框图使用 `negative`。类别名中的不安全字符替换为下划线，过长名称截短。后缀为本次导出从 1 开始的全局序号，至少 6 位，原图扩展名保留。不同批次的序号可能重复，不保证跨批次文件名唯一。

### 导出框级分类 CSV

给 `ImageClassifierFromDetectBox` 用。选图和 `--classes` 与上面的 YOLO 导出相同：sample tag 取并集，样本带有任一 `--sample-tags` 即入选。`head-eye_open_0` 表示类别 `head` 且带 tag `eye_open_0`，`class_id` 是该名字在 `--classes` 里的序号。一次命令写出 `<name>.csv` 和同名 `.json`，文件名是 `--sample-tags` 按给出的顺序用 `_` 拼起来。表头是 `sample_id,detection_id,path_img,class_name,class_id,cx,cy,w,h,img_w,img_h`。`sample_id` 和 `detection_id` 用来把后来的预测对回同一个框。没有 id 的框会让导出停下。`path_img` 相对 CSV 所在目录，指向原图。没有匹配框的图不写行，计入 `negative_images`。一个框都没有则停下，不写文件。已有同名 csv 或 json 时不覆盖。库本身不改。

测试写出的扩展表可以用 `update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py` 写回。`--classes` 的顺序必须和导出时一致。`head-sex_2` 只新增或刷新框标签 `pred_sex_2`，不改 `detection.label`。预测和真值不同时打 `eval_err_class`，不动属性回写的 `err_attr_*` 和已有的 `eval_err`。没跑到的框会清掉这一组类别 `pred_*` 和 `eval_err_class`，并打上 `pred_skip`。有预测的框会清掉 `pred_skip`。`--sample-tag` 把这个标签加到 CSV 里每一张已经在库中的样本上，用来在 FiftyOne 里定位这批数据。已经有的不重复加。框对不上时不改库，问题行写到 `tmp/`。一次命令一张 CSV。

```bash
uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \
  --dataset BBM08S_head \
  --csv /path/to/test_lfwa.csv \
  --classes head-sex_0,head-sex_2 \
  --sample-tag sex_lfwa \
  --dry-run
```

```bash
uv run python scripts/export_box_classes_to_csv.py \
  --dataset BBM08S_head \
  --out-dir /path/to/eye/v302_eye \
  --sample-tags train_v302 \
  --classes head-eye_open_0,head-eye_open_1,head-eye_open_2 \
  --dry-run
```

### 导出关键点训练

写出 RTMPose `CocoWholeBodyFaceDataset` 用的 COCO JSON。一次命令一个 split：`images/` 里是图片，旁边是 `instance_<split>.json`。`--keypoints-field` 只能是 `keypoints`（42 点）或 `keypoints_68`（68 点）。点的顺序和连线用该字段上的骨架。`face_box` 和 `bbox` 都是配对框的像素 `xywh`。可见性按库里的值写出：0 未标注、1 遮挡、2 可见。未标注的点坐标写成 0。框和点配不上、没有这套点、或没有宽高的样本跳过，记在 `tmp/export_coco_keypoints_<数据集>.csv`。同一个 split 里图片文件名重复则停下，不写出文件。没有脸的图不导出。

```bash
uv run python scripts/export_coco_keypoints.py \
  --dataset BBM08S_head \
  --out-dir /path/to/v001_face_42/train \
  --split train \
  --sample-tags kpt_train \
  --keypoints-field keypoints \
  --dry-run
```

验证集把 `--split` 换成 `val`，`--sample-tags` 换成对应 tag，`--out-dir` 换成验证目录。68 点把 `--keypoints-field` 换成 `keypoints_68`，单独一个目录。

## 约定

- 检测框字段默认 `ground_truth`。
- 判断标准：整图共有的用 sample tags（或 sample 字段）；同一张图上两个框可以不同的用 label tags（或 Detection 字段）；类别名、路径、哈希、分组 ID、分数用字段，不进 tags。
- Tag 只表示有/无。需要键值（标注员、日期、置信度）时用字段或 attributes。
- **Sample tags**（选图、排队、整图质量）：
  - 来源 / split：`head`、`train`、`val`、`test`、`train_bed` 等。导入时打上，导出 YOLO 和框级分类 CSV 按它们选图。
  - 工作队列：`relabel`、`review`。App 或 `update_tags.py` 打上，发布 CVAT 按它们选图。
  - CVAT 批次：`cvat_<anno-key>`。`export_cvat_detections.py` 导出成功后打上，表示这张图已在该次任务里。
  - 整图去重：`dup_*`。只描述这张图要不要进训练/复核。
  - 写回批次：`label_*`、`changed`。YOLO 和 CVAT 写回按指定类别替换框；`changed` 表示这张图被这批标注改过。
- 命名：无前缀来源 / split / 队列；`dup_*` 去重；`label_*` 写回批次。
- **Label tags**（`detection.tags`）：只描述单个框，例如 `ignore`、`difficult`、`occluded`、`verified`、`needs_review`。现在不用。不要把 `train` / `relabel` / `dup_`* / `label_`* 复制到框上。YOLO txt 带不走 label tags。
- 类别只写 `detection.label`，不要写进 sample tags 或 label tags。
- 结构化值用字段：`filepath`、`relpath`、`sha256`、`phash`、`dup_group`、`dup_of`、`metadata`。
- App 用来看图、筛数据、打工作流 tag，不在里面画框。工作流 tag 打在 sample 上；只有要标记单个框时才用 label tag。

脚本按动词前缀：`import_` 入库，`update_` 改已有库，`delete_` 删字段，`export_` 导出，`dedup_` 去重，`check_` 只读预检。

```
scripts/
  import_images.py / update_yolo_labels.py
  update_box_and_attrs_from_csv.py / update_face_keypoints.py
  dedup_fiftyone.py
  check_image_dupes.py
  export_yolo.py / export_box_classes_to_csv.py / export_coco_keypoints.py
  update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py
  export_cvat_detections.py / update_cvat_detections.py
  update_label_attributes_from_tags.py / update_tags_from_attributes.py / delete_label_attributes.py
```

```bash
uv run pytest -v
```

原图入库前可按文件内容的完整 SHA-256 统一命名（默认只处理当前层）：

```bash
uv run python scripts/rename_images_by_hash.py /path/to/images --dry-run
uv run python scripts/rename_images_by_hash.py /path/to/images
```

需要处理各级子目录时增加 `--recursive`。扩展名会转为小写；相同内容、相同扩展名的重复图片以 `-2`、`-3` 保留。脚本不会修改标注文件或 FiftyOne 中已有的文件路径，因此应在入库前运行。

## 按图片内容追加 tags

指定目录中的图片先按文件内容 SHA-256 匹配已有数据集。SHA-256 不在库中时，再按感知哈希 `phash` 匹配唯一的样本。只追加 sample tags，保留原标签并去重。文件名和路径不参与匹配，不导入新样本。样本的 `sha256` 和 `phash` 由 `import_images.py` 写入。

```bash
uv run python scripts/update_tags.py \
  --dataset BBM08S_head \
  --images-dir /path/to/selected_images \
  --sample-tags relabel,review \
  --dry-run
```

默认只扫描当前层；包含子目录时加 `--recursive`。确认统计后去掉 `--dry-run` 正式写库。相同内容的多份输入图片只更新对应样本一次。同一个 SHA-256 或同一个 `phash` 对应多个库内样本时跳过该图，不更新；SHA-256 已唯一命中时不再查 `phash`。统计里 `sha256_hits` / `phash_hits` 是命中的图片数，`matched_samples` 是去重后的样本数。未匹配图片、读取失败、感知哈希计算失败、库内缺少哈希及多样本匹配记录到 `tmp/update_tags_<数据集>.csv`（含 `phash` 列，每次运行覆盖，预览也会生成）。整库缺少 `sha256` 或 `phash` 字段时直接报错，提示先补哈希。

