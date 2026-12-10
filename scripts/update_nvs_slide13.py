"""Replace the editable NVS table and captions in the academic deck."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

SLIDE = 'ppt/slides/slide13.xml'
DRAWING = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
EA3D_TABLE_2 = {
    'E-NeRF': ('15.52', '0.622', '0.503'),
    'Event-3DGS': ('14.63', '0.605', '0.518'),
    'EA3D': ('24.89', '0.792', '0.211'),
}
GROUPS = [
    ('论文 · 两视图', 'paper', 'E-NeRF'),
    ('短窗 · 参考源位姿', 'short', 'EvGGS'),
    ('严格留出 · 直接灰度', 'direct', 'IncEventGS'),
    ('严格留出 · 亮度校正', 'log_affine', 'IncEventGS'),
]
RAY_LABELS = {'control': '八叉树', 'plane': '远平面', 'gray': '灰度', 'supervised': '联合监督'}
LAYER_LABELS = {
    'control': 'EPF 504 八叉树',
    'surface': '504 远表面',
    'plane': '504 远平面',
    'gray': '504 灰度',
    'supervised': '504 联合监督',
    'single_budget': '504 等数单层',
    'detail': '504 灰度细节',
}
CONTINUATION_LABELS = {
    'predicted_near': '504 预测相机近视差',
    'predicted_far': '504 预测相机远视差',
    'reference_near': '504 参考相机近视差',
    'reference_far': '504 参考相机远视差',
    'feedback': '504 跨视图体素回注',
    'spatial_control': '504 逐视图体素回注',
    'contrast_normalized': '504 事件亮度约束',
}


def set_text(shape, text):
    spans = shape.findall('.//' + DRAWING + 't')
    if ''.join(span.text or '' for span in spans) == text:
        return
    spans[0].text = text
    for span in spans[1:]:
        span.text = ''


def table_rows(slide, data, rgb=None, head=None, head224=None, strict_pixels=None, layers=None,
               native_ray=None, ray_common=None):
    table = slide.find('.//' + DRAWING + 'tbl')
    header, subheader, *old = table.findall(DRAWING + 'tr')
    has_timing = len(header.findall(DRAWING + 'tc')) == 9
    direct_template, epf_template = map(deepcopy, old[:2])
    previous_rows = {}
    previous_group = ''
    for row in old:
        cells = row.findall(DRAWING + 'tc')
        group, method = (''.join(node.text or '' for node in cell.findall('.//' + DRAWING + 't'))
                         for cell in cells[:2])
        previous_group = group or previous_group
        previous_rows[previous_group, method] = row
        table.remove(row)
    previous_body_height = max(int(row.get('h')) for row in old)
    header.set('h', '240000')
    subheader.set('h', '240000')
    row_height = 170000 if head224 is not None else (
        180000 if head is not None else (190000 if rgb is not None else 220000))
    if layers is not None:
        row_height = 134000 if "supervised" in layers["arms"] else 146000
    layer_arms = {label: arm for arm, label in LAYER_LABELS.items() if layers is not None and arm in layers['arms']}
    continuations = layers.get('validated_continuations', {}) if layers is not None else {}
    if set(continuations) - CONTINUATION_LABELS.keys():
        raise ValueError('Unexpected validated 504 continuation arm')
    continuation_arms = {CONTINUATION_LABELS[arm]: arm for arm in continuations}
    row_count = 0
    groups = list(GROUPS)
    if head is not None:
        groups.insert(2, ('短窗 · 预测源位姿', 'head', 'EPF 504 原头'))
    if layers is not None:
        groups.insert(3, ('短窗 · 随机初始化', 'layers', 'EPF 504 八叉树'))
    if ray_common is not None or native_ray is not None:
        groups = [group for group in groups if group[1] not in ('short', 'head')]
    if continuation_arms:
        index = next(i for i, group in enumerate(groups) if group[1] == 'layers')
        groups.insert(index + 1, ('短窗 · 504 同起点续训', 'continuations', next(iter(continuation_arms))))
    native_labels = {}
    if native_ray is not None:
        arms = [arm for arm in RAY_LABELS if arm in native_ray['arms']]
        baseline = f'EPF 224 {RAY_LABELS[arms[0]]}'
        native_labels = {baseline: arms[0], **{f'224 {RAY_LABELS[arm]}': arm for arm in arms[1:]}}
        index = next(i for i, group in enumerate(groups) if group[1] == 'direct')
        groups.insert(index, ('短窗 · 224 原生训练', 'native_ray', baseline))
    for protocol, key, baseline in groups:
        labels = list(EA3D_TABLE_2) if key == 'paper' else [baseline, '224', '504']
        if key == 'layers':
            labels = list(layer_arms)
            assert labels[0] == baseline
        if key == 'continuations':
            labels = list(continuation_arms)
        if key == 'native_ray':
            labels = list(native_labels)
        if key in ('direct', 'log_affine') and ray_common is not None:
            labels.extend(('504 灰度', '504 联合监督'))
        if key == 'short' and rgb is not None:
            labels.extend(('224（原损失）','504（原损失）'))
        if key == 'head':
            labels = [baseline, '504 像素属性']
            if head224 is not None:
                labels.extend(('224 原头', '224 像素属性'))
        for label in labels:
            row_count += 1
            method = label if key == 'paper' or label == baseline else f'EPF {label}'
            previous = previous_rows.get((protocol, method))
            base_row = previous if previous is not None else (direct_template if label == baseline else epf_template)
            row = deepcopy(base_row)
            row.set('h', str(row_height))
            cells = row.findall(DRAWING + 'tc')
            cells[0].attrib.clear()
            if label == baseline:
                cells[0].set('rowSpan', str(len(labels)))
            else:
                cells[0].set('vMerge', '1')
            values = [protocol if label == baseline else '', method]
            for domain in ('dsec', 'eventscape'):
                if key == 'paper':
                    values.extend(EA3D_TABLE_2[label] if domain == 'dsec' else ['—'] * 3)
                    continue
                if key == 'layers':
                    group = {label_name: layers['arms'][arm][domain]['scores'] for label_name, arm in layer_arms.items()}
                elif key == 'continuations':
                    group = {label_name: continuations[arm][domain]['scores'] for label_name, arm in continuation_arms.items()}
                elif key == 'native_ray':
                    group = {label: native_ray['arms'][arm][domain]['scores'] for label, arm in native_labels.items()}
                elif key == 'head':
                    group = {baseline: head['holdout'][domain]['control'],
                             labels[1]: head['holdout'][domain]['pixel']}
                    if head224 is not None:
                        group.update({labels[2]: head224['holdout'][domain]['control'],
                                      labels[3]: head224['holdout'][domain]['pixel']})
                else:
                    group = data[domain][key]
                if key in ('direct', 'log_affine'):
                    if strict_pixels is not None:
                        strict = strict_pixels['domains'][domain][key]
                        group = {'IncEventGS': strict['IncEventGS'],
                                 **{width: strict[f'{width} pixel'] for width in ('224', '504')}}
                    else:
                        strict = group['outside_train_and_validation']
                        assert strict['224']['queries'] == strict['504']['queries']
                        assert strict['224']['inceventgs'] == strict['504']['inceventgs']
                        group = {'IncEventGS': strict['224']['inceventgs'],
                                 **{width: strict[width]['epf'] for width in ('224', '504')}}
                    if ray_common is not None:
                        current = ray_common['domains'][domain][key]
                        assert all(abs(group['IncEventGS'][metric] - current['IncEventGS'][metric]) < .002
                                   for metric in ('psnr', 'ssim', 'lpips_vgg'))
                        group.update({'504 灰度': current['gray'], '504 联合监督': current['supervised']})
                if label.endswith('（原损失）'):
                    group = {label: rgb['holdout'][domain][f'scores_{label[:3]}']}
                values.extend(
                    [format(group[label].get('matched', group[label])[m], spec)
                     for m, spec in [('psnr', '.3f'), ('ssim', '.4f'), ('lpips_vgg', '.4f')]]
                    if label in group else ['待评测', '—', '—']
                )
            if has_timing:
                values.append(''.join(node.text or '' for node in cells[-1].findall(
                    './/' + DRAWING + 't')) if previous is not None else (
                    '2026-12-10' if key == 'continuations' and continuation_arms[label] == 'predicted_far' else '—'))
            for cell, value in zip(cells, values, strict=True):
                body = cell.find(DRAWING + 'txBody')
                if previous is None:
                    for paragraph in body.findall(DRAWING + 'p')[1:]:
                        body.remove(paragraph)
                set_text(cell, value)
            table.append(row)
    for frame in slide.findall('.//{*}graphicFrame'):
        if frame.find('.//' + DRAWING + 'tbl') is not None:
            if layers is not None:
                caption = next(shape for shape in slide.findall('.//{*}sp')
                               if shape.find('.//{*}cNvPr').get('name') == 'TextBox 7')
                top = int(frame.find('{*}xfrm/' + DRAWING + 'off').get('y'))
                caption_top = int(caption.find('.//' + DRAWING + 'xfrm/' + DRAWING + 'off').get('y'))
                row_height = min(row_height, (caption_top - top - 2 * 240000 - 35000) // row_count)
                for row in table.findall(DRAWING + 'tr')[2:]:
                    row.set('h', str(row_height))
                    if row_height < previous_body_height:
                        for props in row.findall('.//' + DRAWING + 'rPr'):
                            if props.get('sz'):
                                size = int(props.get('sz'))
                                props.set('sz', str(round(size * row_height / previous_body_height)))
            frame.find('{*}xfrm/' + DRAWING + 'ext').set('cy', str(2*240000 + row_count*row_height))


def update(deck, data, output, rgb=None, head=None, head224=None, strict_pixels=None, layers=None,
           native_ray=None, ray_common=None):
    if head is not None and (not head['selected'] or 'pixel' not in head):
        raise ValueError('The pixel-first head must pass validation before displaying holdout scores')
    if head224 is not None and (head is None or not head224['selected']
                               or 'pixel' not in head224 or head224['base_sha256'] != head['base_sha256']):
        raise ValueError('The 224 comparison requires matched 224 and 504 heads that passed validation')
    if native_ray is not None and (not native_ray['selected_on_validation'] or not native_ray['arms']):
        raise ValueError('Native ray holdout requires a head selected on validation')
    if ray_common is not None and (strict_pixels is None or layers is None or ray_common['split'] != 'holdout'):
        raise ValueError('The supplementary ray heads require matched future holdout queries')
    with ZipFile(deck) as source:
        slide = etree.fromstring(source.read(SLIDE))
        text = {
            'TextBox 3': '224 与 504 输入下的新视角合成',
            'TextBox 5': '表 2   DSEC / EventScape（PSNR / SSIM / LPIPS，本地用 VGG）',
            'TextBox 7': 'EA3D 表 2 · DSEC 静态双视图（间隔 50 帧）。E-NeRF／Event-3DGS 用事件与稀疏 RGB 逐场景优化，EA3D 用 RGB＋事件前馈。',
            'TextBox 8': '严格留出仅用未见序列。DSEC Thun 4 个未来查询，EventScape 8 个。亮度校正仅用于评分。',
            'TextBox 9': '短窗与留出使用各自的高斯头。504 由对应 224 权重续训 12k 步。',
        }
        if rgb is not None:
            text['TextBox 9'] = '原损失对照从同一高斯头各训 12k。其余 EPF 504 从对应 224 权重续训 12k。'
        if head is not None:
            text['TextBox 9'] = '504 像素属性对照同初值、同损失各训 12k。原损失对照同初值各训 12k。'
        if head224 is not None:
            text['TextBox 9'] = '短窗用标定内参，DSEC 21 窗、EventScape 463 窗。预测位姿四组各训 12k。'
        if strict_pixels is not None:
            text['TextBox 8'] = strict_pixels.get(
                'caption', '严格留出用两档像素属性头。DSEC Thun 4 个未来查询，EventScape 8 个，亮度校正用于评分。')
        if layers is not None:
            if head224 is None or layers['selected_on_validation'] != 'plane':
                raise ValueError('Expected the paired 224/504 table and validated far-plane choice')
            text['TextBox 9'] = '短窗用标定内参，DSEC 21 窗、EventScape 463 窗。随机初始化组用预测位姿，各训 12k。'
        if ray_common is not None:
            text['TextBox 3'] = '504 主线的新视角合成与 224 对照'
            text['TextBox 8'] = '共同未来帧用拟合前缀源朝向配准。DSEC Thun 4 查询，EventScape Town05 两段共 8 查询。'
            text['TextBox 9'] = '短窗用左事件、标定源内参和预测源位姿。DSEC 21 窗、EventScape 463 窗，各头训练 12k。'
            if layers.get('validated_continuations'):
                text['TextBox 9'] = '短窗 21／463 窗，左事件、标定源内参和预测源位姿。504 续训从联合监督终点再训 12k。'
        table = slide.find('.//' + DRAWING + 'tbl')
        if len(table.find(DRAWING + 'tr').findall(DRAWING + 'tc')) == 9:
            text = {name: value for name, value in text.items()
                    if name not in ('TextBox 7', 'TextBox 8', 'TextBox 9')}
        for shape in slide.findall('.//{*}sp'):
            name = shape.find('.//{*}cNvPr').get('name')
            if name in text:
                updated = text.pop(name)
                current = ''.join(node.text or '' for node in shape.findall('.//' + DRAWING + 't'))
                if name != 'TextBox 3' or not current.startswith('有效性评估：'):
                    set_text(shape, updated)
        if text:
            raise ValueError(f'Slide layout changed. Missing shapes: {list(text)}')
        table_rows(slide, data, rgb, head, head224, strict_pixels, layers, native_ray, ray_common)
        with ZipFile(output, 'w') as result:
            for member in source.infolist():
                result.writestr(member, etree.tostring(slide, encoding='UTF-8', xml_declaration=True)
                                if member.filename == SLIDE else source.read(member))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('deck', 'results', 'output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--rgb-audit',type=Path)
    parser.add_argument('--head-holdout-audit',type=Path)
    parser.add_argument('--head224-holdout-audit',type=Path)
    parser.add_argument('--strict-pixel-audit',type=Path)
    parser.add_argument('--layers-holdout',type=Path)
    parser.add_argument('--native-ray-holdout', type=Path)
    parser.add_argument('--ray-common-holdout', type=Path)
    args = parser.parse_args()
    if args.deck.resolve() == args.output.resolve():
        parser.error('Use a separate output file')
    rgb = json.loads(args.rgb_audit.read_text()) if args.rgb_audit else None
    head = json.loads(args.head_holdout_audit.read_text()) if args.head_holdout_audit else None
    head224 = json.loads(args.head224_holdout_audit.read_text()) if args.head224_holdout_audit else None
    strict = json.loads(args.strict_pixel_audit.read_text()) if args.strict_pixel_audit else None
    layers = json.loads(args.layers_holdout.read_text()) if args.layers_holdout else None
    native = json.loads(args.native_ray_holdout.read_text()) if args.native_ray_holdout else None
    common = json.loads(args.ray_common_holdout.read_text()) if args.ray_common_holdout else None
    update(args.deck, json.loads(args.results.read_text()), args.output, rgb, head, head224, strict, layers, native, common)
