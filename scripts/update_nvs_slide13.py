"""Replace the editable NVS table and captions on page 13 of the academic deck."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

SLIDE = 'ppt/slides/slide13.xml'
DRAWING = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
GROUPS = [
    ('短窗 · 参考源位姿', 'short', 'EvGGS'),
    ('留出 · 直接灰度', 'direct', 'IncEventGS'),
    ('留出 · 亮度校正', 'log_affine', 'IncEventGS'),
]


def set_text(shape, text):
    spans = shape.findall('.//' + DRAWING + 't')
    spans[0].text = text
    for span in spans[1:]:
        span.text = ''


def table_rows(slide, data):
    table = slide.find('.//' + DRAWING + 'tbl')
    header, subheader, *old = table.findall(DRAWING + 'tr')
    direct_template, epf_template = map(deepcopy, old[:2])
    for row in old:
        table.remove(row)
    header.set('h', '280000')
    subheader.set('h', '280000')
    for protocol, key, baseline in GROUPS:
        for label in (baseline, '224', '504'):
            row = deepcopy(direct_template if label == baseline else epf_template)
            row.set('h', '328000')
            cells = row.findall(DRAWING + 'tc')
            cells[0].attrib.clear()
            if label == baseline:
                cells[0].set('rowSpan', '3')
            else:
                cells[0].set('vMerge', '1')
            values = [protocol if label == baseline else '', f'EPF {label}' if label.isdigit() else label]
            for domain in ('dsec', 'eventscape'):
                group = data[domain][key]
                values.extend(
                    [format(group[label].get('matched', group[label])[m], spec)
                     for m, spec in [('psnr', '.3f'), ('ssim', '.4f'), ('lpips_vgg', '.4f')]]
                    if label in group else ['待评测', '—', '—']
                )
            for cell, value in zip(cells, values, strict=True):
                body = cell.find(DRAWING + 'txBody')
                for paragraph in body.findall(DRAWING + 'p')[1:]:
                    body.remove(paragraph)
                for props in body.findall('.//' + DRAWING + 'rPr'):
                    props.set('sz', '1250')
                set_text(cell, value)
            table.append(row)
    for frame in slide.findall('.//{*}graphicFrame'):
        if frame.find('.//' + DRAWING + 'tbl') is not None:
            frame.find('{*}xfrm/' + DRAWING + 'ext').set('cy', str(2*280000 + 9*328000))


def update(deck, data, output):
    with ZipFile(deck) as source:
        slide = etree.fromstring(source.read(SLIDE))
        text = {
            'TextBox 3': '224 与 504 输入下的新视角合成',
            'TextBox 5': '表 2   DSEC / EventScape（PSNR / SSIM / LPIPS-VGG）',
            'TextBox 7': '短窗使用参考源位姿与标定内参。DSEC 21 窗，EventScape 463 窗。',
            'TextBox 8': '严格留出每域 2 片段 × 4 查询。校正仅用于评分。短窗头与留出头使用各自权重。',
            'TextBox 9': 'EPF 504 由对应 EPF 224 权重续训 12k 步。全零事件与等预算对照见逐窗归档。',
        }
        for shape in slide.findall('.//{*}sp'):
            name = shape.find('.//{*}cNvPr').get('name')
            if name in text:
                set_text(shape, text.pop(name))
        if text:
            raise ValueError(f'Slide layout changed. Missing shapes: {list(text)}')
        table_rows(slide, data)
        with ZipFile(output, 'w') as result:
            for member in source.infolist():
                result.writestr(member, etree.tostring(slide, encoding='UTF-8', xml_declaration=True)
                                if member.filename == SLIDE else source.read(member))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('deck', 'results', 'output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.deck.resolve() == args.output.resolve():
        parser.error('Use a separate output file')
    update(args.deck, json.loads(args.results.read_text()), args.output)
