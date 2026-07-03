# 训练数据目录

```text
manual/       人工确认的图片与 YOLO 标签
raw/          待自动标注的原始图片及自动标签
review/       pending/reviewed/approved 审核区
images/       重建后的 train/val/test 图片
labels/       重建后的 train/val/test 标签
reserve/      暂不参与训练的备用图片
temp/         初始训练临时划分，可随时删除
.jobs/        训练 Job 状态与日志
```

`dataset.yaml`、`dataset_manifest.json` 和以上数据目录均由系统管理。不要手工把未审核的 `raw/labels` 复制到正式数据集。

## 开放网络图片

`scripts/download_open_pear_images.py` 只从 iNaturalist 与 Wikimedia Commons 获取许可明确的梨属开花图片，并写入 `reserve/images/`。图片不会自动进入正式训练集。

- `reserve/open_image_sources.csv`：作者、许可证、来源链接、物种和采集组清单。
- `reserve/open_image_sources.json`：机器可读的完整来源记录。
- 导入前应删除花朵过小、主体遮挡、非梨花或无法判断状态的图片。
- “开花”不等同于“已授粉”，必须按本项目标注规范人工确认三类标签。
- 同一观察记录使用清单中的相同 `group_id`，防止相近图片跨 train/val/test。
