"""先合并完全重复记录，再按全库 pHash 汉明距离 <8 分组。

预览：uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head --dry-run
正式：uv run python scripts/dedup_fiftyone.py --dataset BBM08S_head

SHA-256 或有效 pHash 相同的样本传递归组。每组保留有效 pHash 最小的样本，
并列取 ID 最小者，清除其 keep_*/drop_* 标签。正式运行删除其余数据库记录，保留原图。
剩余代表按 pHash 升序，加入首个与所有成员距离均小于 8 的组。

有 keep_8 的相似组保留全部 keep_8，其余补 drop_8。无 keep_8 的组取 ID 最小者为 keep_8。
单张不新增标签，已有 keep_8 保留。dry-run 仅打印计划统计，临时索引自动清理。
仅使用入库的 SHA-256、pHash 与标签，不读取或解码原图；组号使用锚点 pHash 的十六进制文本。
"""

import argparse
import json
import os
import resource
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
from pymongo import MongoClient

from data_management.utils.phash import parse_phash_int


def ingest(db, documents):
    """Union samples through either hash using a disk-backed parent/index."""
    db.executescript("""
        PRAGMA cache_size=-16384;
        PRAGMA temp_store=FILE;
        CREATE TABLE samples(id INTEGER PRIMARY KEY, sid TEXT, parent INTEGER, h TEXT,
                             was_drop INTEGER, was_keep INTEGER);
        CREATE TABLE keys(kind INTEGER, value TEXT, first INTEGER, PRIMARY KEY(kind,value)) WITHOUT ROWID;
    """)

    def root(i):
        while True:
            parent, = db.execute("SELECT parent FROM samples WHERE id=?", (i,)).fetchone()
            if parent == i:
                return i
            grand, = db.execute("SELECT parent FROM samples WHERE id=?", (parent,)).fetchone()
            db.execute("UPDATE samples SET parent=? WHERE id=?", (grand, i))
            i = grand

    for i, doc in enumerate(documents, 1):
        value = parse_phash_int(str(doc.get("phash") or "").strip())
        h = None if value is None else f"{value:016x}"
        sha = str(doc.get("sha256") or "").lower().strip()
        tags = doc.get("tags") or []
        db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?)",
                   (i, str(doc["_id"]), i, h, int("drop_8" in tags), int("keep_8" in tags)))
        leader = i
        for kind, key in enumerate((sha, h)):
            if not key:
                continue
            cur = db.execute("INSERT OR IGNORE INTO keys VALUES(?,?,?)", (kind, key, i))
            if not cur.rowcount:
                first, = db.execute("SELECT first FROM keys WHERE kind=? AND value=?", (kind, key)).fetchone()
                other = root(first)
                db.execute("UPDATE samples SET parent=? WHERE id=?", (min(leader, other), max(leader, other)))
                leader = min(leader, other)
        if i % 50000 == 0:
            db.commit()
            print(f"Read {i} samples", flush=True)

    for i, in db.execute("SELECT id FROM samples ORDER BY id"):
        db.execute("UPDATE samples SET parent=? WHERE id=?", (root(i), i))
    db.executescript("""
        CREATE INDEX components ON samples(parent);
        CREATE TABLE reps AS SELECT parent, sid, h, copies,
            was_keep AND copies=1 was_keep, was_drop AND copies=1 was_drop FROM (
            SELECT *, count(*) OVER (PARTITION BY parent) copies, row_number() OVER (
                PARTITION BY parent ORDER BY h IS NULL, h, sid
            ) AS position FROM samples
        ) WHERE position=1;
        CREATE UNIQUE INDEX rep_ids ON reps(sid);
        CREATE INDEX rep_hash ON reps(h);
    """)


def disk_array(directory, name, length, dtype):
    return np.memmap(directory / name, mode="w+", shape=(max(1, length),), dtype=dtype)[:length]


def group_level(hashes, directory):
    """Sorted first-fit groups, with all pairwise Hamming distances below 8."""
    n = len(hashes)
    ids = disk_array(directory, "groups", n, "int32")
    anchors = disk_array(directory, "anchors", n, "uint64")
    anchor_ids = disk_array(directory, "anchor_ids", n, "int32")
    links = disk_array(directory, "links", n, "int32")
    heads = disk_array(directory, "heads", n, "int32")
    heads[:] = -1
    count = 0
    for i, value in enumerate(hashes):
        h = int(value)
        target = i
        for start in range(0, count, 32768):
            block = anchors[start:min(start + 32768, count)]
            for offset in np.flatnonzero(np.bitwise_count(block ^ value) < 8):
                candidate = int(anchor_ids[start + offset])
                pos = heads[candidate]
                while pos >= 0 and (h ^ int(hashes[pos])).bit_count() < 8:
                    pos = links[pos]
                if pos < 0:
                    target = candidate
                    break
            if target != i:
                break
        if target == i:
            anchors[count] = value
            anchor_ids[count] = i
            count += 1
        ids[i] = target
        links[i] = heads[target]
        heads[target] = i
    return ids


def analyze(db, directory):
    n, = db.execute("SELECT count(h) FROM reps").fetchone()
    hashes = disk_array(directory, "hashes", n, "uint64")
    ordered = "SELECT sid,h FROM reps WHERE h IS NOT NULL ORDER BY h"
    for i, (_, h) in enumerate(db.execute(ordered)):
        hashes[i] = int(h, 16)
    ids = group_level(hashes, directory)
    db.execute("CREATE TABLE grouped(sid TEXT PRIMARY KEY, anchor TEXT)")
    db.executemany("INSERT INTO grouped VALUES(?,?)",
                   ((sid, f"{int(hashes[ids[i]]):016x}") for i, (sid, _) in enumerate(db.execute(ordered))))
    db.executescript("""
        CREATE TABLE groups AS SELECT anchor,count(*) size,sum(was_keep) keeps,min(sid) first_id
        FROM reps JOIN grouped USING(sid) GROUP BY anchor HAVING count(*)>1;
        CREATE UNIQUE INDEX group_ids ON groups(anchor);
        CREATE TABLE plan AS SELECT sid, anchor,
            CASE WHEN was_keep OR (keeps=0 AND sid=first_id) THEN 'keep_8' ELSE 'drop_8' END tag
        FROM grouped JOIN groups USING(anchor) JOIN reps USING(sid);
        CREATE UNIQUE INDEX plan_ids ON plan(sid);
    """)
    samples, = db.execute("SELECT count(*) FROM samples").fetchone()
    reps, = db.execute("SELECT count(*) FROM reps").fetchone()
    groups, inherited, members = db.execute(
        "SELECT count(*),count(*) FILTER (WHERE keeps>0),total(size) FROM groups").fetchone()
    existing, new, add_drop, drops = db.execute("""
        SELECT count(*) FILTER (WHERE tag='keep_8' AND was_keep),
               count(*) FILTER (WHERE tag='keep_8' AND NOT was_keep),
               count(*) FILTER (WHERE tag='drop_8' AND NOT was_drop),
               count(*) FILTER (WHERE tag='drop_8') FROM plan JOIN reps USING(sid)
    """).fetchone()
    return dict(samples=samples, representatives=reps, to_delete=samples-reps, groups=groups,
                existing_keep_groups=inherited, existing_group_keeps=existing, new_keep_8=new,
                add_drop_8=add_drop, group_drop_8=drops, singletons=n-int(members),
                missing_phash_representatives=reps-n,
                peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))


def apply(dataset, db):
    import fiftyone as fo

    field = "phash_group_8"
    if not dataset.has_field(field):
        dataset.add_sample_field(field, fo.StringField)
    elif not isinstance(dataset.get_field(field), fo.StringField):
        raise TypeError(f"{field} must be a string field")

    # Reset survivors before deletion so interrupted runs cannot inherit old decisions.
    for sid, in db.execute("SELECT sid FROM reps WHERE copies>1"):
        sample = dataset[sid]
        sample.tags = [t for t in sample.tags if not t.startswith(("keep_", "drop_"))]
        sample[field] = None
        sample.save()
    copies = db.execute("SELECT sid FROM samples WHERE NOT EXISTS (SELECT 1 FROM reps WHERE reps.sid=samples.sid)")
    while batch := copies.fetchmany(256):
        dataset.delete_samples([sid for sid, in batch])

    for sample in dataset.select_fields(["tags", field]).iter_samples(autosave=True):
        row = db.execute("""SELECT p.anchor,p.tag FROM reps r
                            LEFT JOIN plan p USING(sid) WHERE r.sid=?""", (sample.id,)).fetchone()
        if row is None:
            continue
        anchor, tag = row
        existing = sample.tags or []
        if tag is None and "keep_8" in existing:
            tag = "keep_8"
        roles = [t for t in existing if t in ("keep_8", "drop_8")]
        desired = [tag] if tag else []
        if roles != desired:
            sample.tags = [t for t in existing if t not in ("keep_8", "drop_8")] + desired
        if sample[field] != anchor:
            sample[field] = anchor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="BBM08S_head")
    parser.add_argument("--dry-run", action="store_true", help="Preview only; print totals")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        db = sqlite3.connect(directory / "index.sqlite")
        uri = os.getenv("FIFTYONE_DATABASE_URI", "mongodb://127.0.0.1:27017")
        with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
            database = client[os.getenv("FIFTYONE_DATABASE_NAME", "fiftyone")]
            meta = database.datasets.find_one({"name": args.dataset}, {"sample_collection_name": 1})
            if not meta:
                parser.error(f"Unknown dataset {args.dataset}")
            collection = database[meta["sample_collection_name"]]
            collection_address = client.address
            with collection.find({}, {"sha256":1, "phash":1, "tags":1}).batch_size(512) as docs:
                ingest(db, docs)
        summary = analyze(db, directory)
        if not args.dry_run:
            os.environ.setdefault("FIFTYONE_DATABASE_URI", uri)
            import fiftyone as fo

            dataset = fo.load_dataset(args.dataset)
            target = dataset._sample_collection
            if target.full_name != collection.full_name or target.database.client.address != collection_address:
                raise RuntimeError("Read and write connections must address the same sample collection")
            apply(dataset, db)
        db.close()
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
