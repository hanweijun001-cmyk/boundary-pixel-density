"""Compare raw detections, AP and median latency for two evaluation outputs."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path


def read(folder, name):
    return json.loads((folder/f'{name}.json').read_text(encoding='utf-8'))


def load(folder):
    images = read(folder, 'images')
    names = {row['image_id']: row['file_name'] for row in images}
    if not names or len(names) != len(images):
        raise ValueError(f'Empty or duplicate image IDs: {folder}')
    predictions = {image_id: [] for image_id in names}
    for detection in read(folder, 'predictions'):
        predictions[detection['image_id']].append(detection)
    return names, predictions, read(folder, 'summary')


def compare(ref_dir, new_dir):
    ref_names, ref, ref_summary = load(ref_dir)
    new_names, new, new_summary = load(new_dir)
    for key in ('weights_sha256', 'split', 'condition', 'seed', 'handling', 'imgsz'):
        if ref_summary[key] != new_summary[key]:
            raise ValueError(f'{key} differs between runs')
    if ref_names != new_names:
        mismatches = sorted(i for i in ref_names.keys() | new_names.keys()
                            if ref_names.get(i) != new_names.get(i))
        raise ValueError(f'Image IDs or filenames differ: {mismatches[:10]}')

    def order(det):
        return det['category_id'], det['score'], det['bbox']

    count_changes, differences = [], []
    category_changes = 0
    for image_id in ref_names:
        a, b = ref[image_id], new[image_id]
        if len(a) != len(b):
            count_changes.append((image_id, len(a), len(b)))
            continue
        box_max = score_max = 0.
        sorted_pairs = zip(sorted(a, key=order), sorted(b, key=order))
        for old, current in sorted_pairs:
            categories_differ = old['category_id'] != current['category_id']
            category_changes += int(categories_differ)
            box_max = max(box_max, *(abs(x-y) for x, y in zip(old['bbox'], current['bbox'])))
            score_max = max(score_max, abs(old['score'] - current['score']))
        differences.append((image_id, box_max, score_max))

    equal_counts = len(ref_names) - len(count_changes)
    box_max = max((row[1] for row in differences), default=0.)
    score_max = max((row[2] for row in differences), default=0.)
    ap = {k: new_summary[k] - ref_summary[k] for k in ('AP', 'AP50', 'AP_small')}
    ref_latency = ref_summary['latency_median_ms']
    ratio = new_summary['latency_median_ms'] / ref_latency if ref_latency > 0 else float('nan')
    print(f'Equal prediction counts: {equal_counts}/{len(ref_names)} '
          f'({equal_counts/len(ref_names):.3%})')
    print(f'Equal-count images: max abs box delta {box_max:.8g} px, '
          f'max abs score delta {score_max:.8g}, category disagreements {category_changes}')
    print('Metric deltas (new - ref, points): ' +
          ', '.join(f'{key}={value:+.8g}' for key, value in ap.items()))
    print(f'Median latency ratio (new/ref): {ratio:.6g}')
    passed = (equal_counts * 1000 >= len(ref_names) * 995 and box_max <= .5
              and all(isfinite(value) and
                      (abs(value) <= .05 or isclose(abs(value), .05, rel_tol=0., abs_tol=1e-12))
                      for value in ap.values()))
    if not passed:
        for iid, a, b in sorted(count_changes, key=lambda row: -abs(row[1]-row[2]))[:5]:
            print(f'Image {iid} ({ref_names[iid]}): prediction count {a} -> {b}')
        for iid, box, score in sorted(differences, key=lambda row: (-row[1], -row[2]))[:5]:
            print(f'Image {iid} ({ref_names[iid]}): max box delta {box:.8g} px, '
                  f'max score delta {score:.8g}')
    print('PASS' if passed else 'FAIL')
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ref_dir', type=Path)
    parser.add_argument('new_dir', type=Path)
    args = parser.parse_args()
    try:
        return 0 if compare(args.ref_dir, args.new_dir) else 1
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f'FAIL: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
