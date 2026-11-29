"""Plot paired EvGGS and EPF first-window renders for DSEC and EventScape."""

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from summarize_attribute_supervision import read_json


def plot(archive, run_root, out):
    rows = []
    font = ImageFont.truetype('DejaVuSans.ttf', 19)
    for dataset, name in (('dsec', 'DSEC'), ('eventscape', 'EventScape')):
        record, = read_json(run_root / 'external_nvs' / f'{dataset}_preview.json')['results']
        key = record['sequence'], record['frame']
        epf_rows = read_json(archive / f'epf_pixel_centers_{dataset}.json')
        if (epf_rows[0]['sequence'], epf_rows[0]['frame']) != key:
            raise ValueError(f'{dataset} previews use different windows')
        preview = run_root / 'external_nvs' / f'preview_{dataset}'
        stem = f'{key[0].replace("/", "_")}_{key[1]}'
        target = Image.open(preview / f'{stem}_target.png').convert('L')
        evggs = Image.open(preview / f'{stem}_matched.png').convert('L')
        epf = Image.open(run_root / 'external_nvs_pixel_centers' / dataset / 'preview_test.png').convert('L')
        w, h = target.size
        if epf.size != (5*w, h) or ImageChops.difference(target, epf.crop((0, 0, w, h))).getbbox():
            raise ValueError(f'{dataset} previews must have identical target pixels')
        height = h * 480 // w
        row = Image.new('RGB', (1472, height + 70), 'white')
        draw = ImageDraw.Draw(row)
        a, b = record['sources']
        draw.text((8, 6), f"{name} · {key[0]} · frames {a}, {b} → {record['target']}", font=font, fill='black')
        panels = [
            ('Target grayscale', target),
            (f"EvGGS official · {record['matched']['psnr']:.2f} dB", evggs),
            (f"EPF · {epf_rows[0]['matched']['psnr']:.2f} dB", epf.crop((3*w, 0, 4*w, h))),
        ]
        for col, (label, panel) in enumerate(panels):
            x = 8 + col * 488
            draw.text((x, 35), label, font=font, fill='black')
            row.paste(panel.resize((480, height), Image.Resampling.LANCZOS), (x, 64))
        rows.append(row)
    figure = Image.new('RGB', (rows[0].width, sum(row.height for row in rows)), 'white')
    offset = 0
    for row in rows:
        figure.paste(row, (0, offset))
        offset += row.height
    figure.save(out, optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'run_root', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.archive, args.run_root, args.out)
