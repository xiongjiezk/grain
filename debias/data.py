"""Parse official DMSD-CL splits without executing dataset contents."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path


def load_splits(data_dir):
    root = Path(data_dir).resolve()
    result, report = {}, {'source': str(root), 'files': {}, 'splits': {}}
    def read(path):
        report['files'][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path.read_text(encoding='utf-8').splitlines()
    for split in ('train', 'valid', 'test', 'ood'):
        ids = [str(x) for x in ast.literal_eval('\n'.join(read(root / f'{split}_id.txt')))]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate IDs in {split}_id.txt')
        records = {}
        path = root / 'clean_data' / ('ood_all.txt' if split == 'ood' else f'{split}.txt')
        changed_labels = 0
        for line_no, line in enumerate(read(path), 1):
            if not line.strip():
                continue
            try:
                if split == 'ood':
                    # Text is unquoted and may itself contain commas.
                    image, rest = line.strip()[1:-1].split(',', 1)
                    text, label = rest.rsplit(',', 1)
                    image, label = image.strip(), int(label)
                    key = 'o' + image
                else:
                    row = ast.literal_eval(line)
                    if len(row) != (3 if split == 'train' else 4):
                        raise ValueError('Unexpected number of columns')
                    key, text, label = str(row[0]), row[1], int(row[-1])
                    image = key
                    changed_labels += int(row[2] != row[-1])
                if label not in (0, 1) or not isinstance(text, str) or not image.isdigit():
                    raise ValueError('Invalid image ID, text or binary label')
                record = dict(id=key, image=image, text=text, label=label)
                if key in records and records[key] != record:
                    raise ValueError(f'Conflicting duplicate ID {key}')
                records.setdefault(key, record)
            except Exception as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc
        missing = set(ids) - records.keys()
        if missing:
            raise ValueError(f'{split}: IDs missing from source: {sorted(missing)[:5]}')
        result[split] = [records[key] for key in ids]
        report['splits'][split] = dict(samples=len(ids), labels=dict(Counter(r['label'] for r in result[split])),
            source_unique_ids=len(records), differing_label_columns=changed_labels)
    for a, b in (('train','valid'), ('train','test'), ('valid','test')):
        overlap = {r['image'] for r in result[a]} & {r['image'] for r in result[b]}
        if overlap:
            raise ValueError(f'Image overlap between {a} and {b}: {len(overlap)}')
    report['ood_image_overlap'] = {s: len({r['image'] for r in result[s]} &
        {r['image'] for r in result['ood']}) for s in ('train','valid','test')}
    return result, report


def write_prepared(splits, report, output_dir):
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (target / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    (target / 'manifest.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


def check_images(splits, image_dir):
    missing = [image for image in sorted({r['image'] for rows in splits.values() for r in rows})
               if not (Path(image_dir) / f'{image}.jpg').is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing images under {image_dir}; examples: {missing[:5]}')
