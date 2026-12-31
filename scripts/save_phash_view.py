"""保存按相邻图片 pHash 汉明距离排列的 FiftyOne 视图。"""

import argparse
from collections import defaultdict

from data_management.utils.phash import normalize_hash, parse_phash_int


def order_samples(ids, hashes):
    groups = defaultdict(list)
    missing = []
    for sample_id, raw in zip(ids, hashes, strict=True):
        value = parse_phash_int(normalize_hash(raw))
        if value is None:
            missing.append(sample_id)
        else:
            groups[value].append(sample_id)

    ordered = []
    if groups:
        current = min(groups)
        while True:
            ordered.extend(sorted(groups.pop(current)))
            if not groups:
                break
            # Break distance ties by hash so ordering is reproducible.
            current = min(groups, key=lambda h: ((current ^ h).bit_count(), h))

    ordered.extend(sorted(missing))
    return ordered, len(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="FiftyOne 数据集名")
    parser.add_argument("--view-name", default="phash-neighbors", help="保存的视图名")
    parser.add_argument("--overwrite", action="store_true", help="更新已有同名视图")
    args = parser.parse_args()

    import fiftyone as fo

    dataset = fo.load_dataset(args.dataset)
    if "phash" not in dataset.get_field_schema():
        parser.error("数据集缺少 phash 字段")
    if not args.overwrite and args.view_name in dataset.list_saved_views():
        parser.error("视图已存在，更新它请加 --overwrite")

    ids, hashes = dataset.values(["id", "phash"])
    ordered, missing = order_samples(ids, hashes)
    if len(ordered) == missing:
        parser.error("没有可用于排序的 pHash")
    view = dataset.select(ordered, ordered=True)
    dataset.save_view(args.view_name, view, overwrite=args.overwrite)
    print(f"已保存 {args.view_name}，共 {len(ordered)} 张，缺少有效 pHash 的 {missing} 张排在末尾。")


if __name__ == "__main__":
    main()
