# data_management

用 FiftyOne 管理图片路径、标签和标注，用 CVAT 修订标注，再按训练任务导出数据。导入时图片留在原目录。

## 快速开始

在仓库的 `data_management` 目录执行：

```bash
uv sync
uv run fiftyone datasets list
uv run fiftyone app launch <dataset>
```

手动启动 MongoDB 或连接已有数据库时，请让 App 和脚本使用同一个 `FIFTYONE_DATABASE_URI`。启动 CVAT、设置连接、备份恢复和 App 筛选见[运维说明](docs/operations.md)。

## 数据流程

### 1. 检查并导入图片

- **图片门禁**：用 [check_image_dupes.py](scripts/check_image_dupes.py) 检查候选图片中的损坏、异常和重复文件。正式运行后，将输出中的 `new/` 交给导入脚本。
- **导入图片**：用 [import_images.py](scripts/import_images.py) 建立 FiftyOne 样本、记录哈希和图片元数据，并按来源或 split 打 sample tags。

#### 入库图片规范

- **文件完整**：图片必须能正常解码，宽、高均大于 0，并且只有一帧。损坏、截断、动画和多页图片需先处理。
- **格式一致**：文件扩展名须与实际编码格式一致。图片门禁默认扫描 `.bmp`、`.gif`、`.jpeg`、`.jpg`、`.png`、`.tif`、`.tiff`、`.webp`。
- **方向正确**：图片像素本身须朝向正确，EXIF Orientation 须缺失或为 `1`。如需旋转或镜像，先把变换应用到像素并移除 Orientation 标签；已有检测框或关键点坐标也须对应处理后的图片。
- **入库前筛重**：新图片先过图片门禁，从输出的 `new/` 导入。需要和已入库图片一起查重时，给门禁指定 `--dataset`。
- 入库后保持图片路径稳定，移动或重命名后须同步更新 `filepath`。

### 2. 补充标注和复核重复样本

- **YOLO 框**：用 [update_yolo_labels.py](scripts/update_yolo_labels.py) 给已入库图片补充或更新检测框。COCO 80 类的 YOLO 数据同样先导入图片，再按 split 写回框。
- **CSV 框和属性**：用 [update_box_and_attrs_from_csv.py](scripts/update_box_and_attrs_from_csv.py) 给已入库图片写入检测框和整数属性。
- **人脸关键点**：用 [update_face_keypoints.py](scripts/update_face_keypoints.py) 导入 COCO 人脸标注。42 点和 68 点分别写入 `keypoints` 和 `keypoints_68`。
- **库内去重**：用 [dedup_fiftyone.py](scripts/dedup_fiftyone.py) 先按相同 SHA-256 或 pHash 删除多余的数据库记录，再按 pHash 距离 <8 分组。加 `--dry-run` 仅在终端预览。正式运行清除完全重复组代表原有的 `keep_*`、`drop_*` 标签；相似组保留全部已有 `keep_8`，无 `keep_8` 的组直接选 ID 最小者。仅依据已保存的哈希和标签，不读取或解码图片；磁盘原图保留。

### 3. 在 CVAT 修订标注

- **检测框**：用 [export_cvat_detections.py](scripts/export_cvat_detections.py) 按 sample tags 发起任务，修订后用 [update_cvat_detections.py](scripts/update_cvat_detections.py) 按同一 `--anno-key` 写回。
- **人脸关键点**：用 [export_cvat_keypoints.py](scripts/export_cvat_keypoints.py) 上传人脸框和骨架，再用 [update_cvat_keypoints.py](scripts/update_cvat_keypoints.py) 写回。42 点和 68 点使用各自的字段、骨架配置和 CVAT 项目。
- **年龄等框属性**：需要在 CVAT 编辑由框 tag 表示的年龄时，先用 [update_label_attributes_from_tags.py](scripts/update_label_attributes_from_tags.py) 转成字段，再导出到包含该属性的项目。标注写回后，如训练导出依赖 tag，用 [update_tags_from_attributes.py](scripts/update_tags_from_attributes.py) 同步回 tag。
```bash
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
### 4. 导出训练数据

- **YOLO 检测数据**：用 [export_yolo.py](scripts/export_yolo.py) 按样本标签导出训练、验证或测试数据。
- **框级分类 CSV**：用 [export_boxes_to_csv.py](scripts/export_boxes_to_csv.py) 按原始类别（`--labels`）或类别与标签组合（`--label-tags`）导出分类数据，例如 `--label-tags head-eye_open_0,head-eye_open_1`。
- **框属性 CSV**：用 [export_box_and_attrs_to_csv.py](scripts/export_box_and_attrs_to_csv.py) 导出按检测框组织的多属性训练或评估数据。
- **COCO 人脸关键点**：用 [export_coco_keypoints.py](scripts/export_coco_keypoints.py) 准备 RTMPose 的 `CocoWholeBodyFaceDataset` 数据。

### 5. 写回预测并复核

- **分类预测**：用 [分类预测写回脚本](scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py) 将预测标签和分类错误标记写回原框。
- **属性预测**：用 [属性预测写回脚本](scripts/update_detection_pred_and_eval_tags_from_box_attr_prediction_csv.py) 将预测标签和各属性的错误标记写回原框。之后在 FiftyOne App 中筛选并复核。
- **检测预测和漏检误检**：用 [检测复核写回脚本](scripts/update_detection_eval_from_detect_boxes_csv.py) 把评估框写入 `predictions`，再按 FiftyOne 当前真值框重算。预测框打 `eval_tp`、`eval_fp_dup`、`eval_fp_loc`、`eval_fp_bg`。未配对的真值框复制到该预测字段并打 `eval_fn`。真值字段不改。多个模型写入各自的预测字段。`--classes` 必填，按 class id 顺序对应 `detection.label`。`--sample-tag` 只标记这一波写回覆盖的样本。
- **用检测框移动真值**：用 [真值框移动脚本](scripts/update_ground_truth_from_detections.py) 把已匹配检测框的坐标写回 `ground_truth`。`--sample-tags` 命中任意一个样本标签即可。`--source-tags eval_tp` 只使用带该标签的源框。`--dry-run` 只预览，不加则写入。

## 操作约定

- 检测框字段默认是 `ground_truth`。来源、split 和复核队列用 sample tags，单个框的标记用 label tags，类别用 `detection.label`，结构化属性用字段。
- 对支持 `--dry-run` 的脚本，先预览统计，再正式执行。部分脚本预览时也会生成 `tmp/` 中的报告。
- 查参数、输出和示例时，阅读链接指向的脚本开头，或运行 `uv run python scripts/<脚本名>.py --help`。
- 常用维护入口：[按图片内容追加 sample tags](scripts/update_tags.py)、[检查异常框](scripts/check_box_bounds.py)、[删除框属性](scripts/delete_label_attributes.py)、[删除样本字段](scripts/delete_sample_fields.py)、[入库前按内容哈希重命名](scripts/rename_images_by_hash.py)。

## 测试

```bash
uv run pytest -m "not cli"
uv run pytest -m cli   # 需要本地测试数据
```

