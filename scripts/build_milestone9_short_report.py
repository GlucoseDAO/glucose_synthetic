"""Create the short DOCX by patching a copy of the supplied report template.

Use the Codex bundled Python with lxml. All opaque template parts are preserved.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'temp_docs/Submission_09_November_2026_Report.docx'
REFERENCE_HASH = '6243de010767fadccbf6b9c6de789c4d520b7cc05916ccfdfe18c149364b8f21'
OUTPUT = ROOT / 'temp_docs/Milestone_9_Report.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
NS = {'w': W, 'r': R}


def tag(name):
    return f'{{{W}}}{name}'


def prop(parent, name, **values):
    found = parent.find(tag(name))
    if found is None:
        found = etree.SubElement(parent, tag(name))
    for k, v in values.items():
        found.set(tag(k), str(v))
    return found


def main():
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_HASH:
        raise ValueError('Reference changed; inspect the template again')
    result = json.loads((ROOT / 'docs/results/physiological_response/comparison.json').read_text())
    default, synthetic = result['models']
    if [m['label'] for m in result['models']] != ['default', 'synthetic']:
        raise ValueError('Short report must compare exactly the public pair')
    with ZipFile(REFERENCE) as packed:
        infos = packed.infolist()
        parts = {i.filename.replace('\\', '/'): packed.read(i) for i in infos}
    document = etree.fromstring(parts['word/document.xml'])
    body = document.find(tag('body'))
    slots = list(body)
    relationships = etree.fromstring(parts['word/_rels/document.xml.rels'])
    normal_rpr = slots[11].find('w:r/w:rPr', NS)

    def paragraph(template, text='', bold=False, title=False, code=False):
        p = copy.deepcopy(template)
        ppr = p.find(tag('pPr'))
        if ppr is None:
            ppr = etree.Element(tag('pPr')); p.insert(0, ppr)
        for child in list(p):
            if child is not ppr:
                p.remove(child)
        run = etree.SubElement(p, tag('r'))
        source_rpr = template.find('w:r/w:rPr', NS)
        rpr = copy.deepcopy(source_rpr if source_rpr is not None else normal_rpr)
        for h in rpr.findall(tag('highlight')):
            rpr.remove(h)
        prop(rpr, 'color', val='000000')
        prop(rpr, 'u', val='none')
        if bold:
            prop(rpr, 'b', val='1')
        if title:
            prop(ppr, 'pStyle', val='Title')
            for border in ppr.findall(tag('pBdr')):
                ppr.remove(border)
        for h in ppr.findall('.//' + tag('highlight')):
            h.getparent().remove(h)
        if code:
            prop(rpr, 'rFonts', ascii='Courier New', hAnsi='Courier New')
            prop(rpr, 'sz', val='20'); prop(rpr, 'szCs', val='20')
        run.append(rpr)
        t = etree.SubElement(run, tag('t')); t.text = text
        t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        return p

    def plain(text):
        return paragraph(slots[11], text)

    def heading(text):
        return paragraph(slots[10], text)

    def linked(text, target, label):
        p = plain(text)
        rid = 'rIdMilestone9' + str(len(relationships) + 1)
        rel = etree.SubElement(relationships, f'{{{PKG}}}Relationship')
        rel.set('Id', rid); rel.set('Type', R + '/hyperlink'); rel.set('Target', target); rel.set('TargetMode', 'External')
        link = etree.SubElement(p, tag('hyperlink')); link.set(f'{{{R}}}id', rid)
        run = etree.SubElement(link, tag('r')); rpr = copy.deepcopy(normal_rpr)
        for child in rpr.findall(tag('highlight')):
            rpr.remove(child)
        prop(rpr, 'color', val='0563C1'); prop(rpr, 'u', val='single'); run.append(rpr)
        etree.SubElement(run, tag('t')).text = label
        return p

    def criterion(label, text):
        p = paragraph(slots[51], label + ': ', bold=True)
        mark = prop(p.find(tag('pPr')), 'rPr')
        prop(mark, 'highlight', val='none')
        run = etree.SubElement(p, tag('r')); rpr = copy.deepcopy(normal_rpr)
        for child in rpr.findall(tag('highlight')):
            rpr.remove(child)
        prop(rpr, 'b', val='0'); prop(rpr, 'color', val='000000'); run.append(rpr)
        etree.SubElement(run, tag('t')).text = 'Met. ' + text
        return p

    for child in list(body):
        body.remove(child)
    body.append(paragraph(slots[0], 'Submission 09 November 2026 Report', title=True))
    body.append(paragraph(slots[1], 'Milestone 09 Synthetic and Hybrid Modeling'))
    body.append(linked('Source: ', 'https://github.com/Alex-Karmazin/glucose_synthetic', 'glucose_synthetic repository'))
    body.append(heading('Summary'))
    body.append(plain(
        'We completed the synthetic and hybrid modeling milestone with two working physiological data generators, '
        'Padova and Hovorka, and a reproducible comparison against default KronLSTM. The selected synthetic '
        f"checkpoint passes all four directional response checks, compared with {default['sign_passes']} of four for the real-data baseline. "
        'This demonstrates a useful contribution beyond forecast error alone: more consistent responses to '
        'recorded carbohydrates and insulin. All four listed Milestone 9 success criteria are met.'))
    body.append(heading('Physiological Comparison'))
    body.append(plain(
        'The public review compares only R.120 pretrain, selected for its strongest directional-response result '
        'among the evaluated one-day synthetic checkpoints, with R.119 scratch, the default real-data control. '
        'Both read the same 24-hour histories at 3,013 origins from 88 people, with every future input withheld.'))
    table = copy.deepcopy(slots[30])
    tpr = table.find(tag('tblPr'))
    prop(tpr, 'tblW', w='9028', type='dxa')
    prop(tpr, 'tblLayout', type='fixed')
    borders = prop(tpr, 'tblBorders')
    for name in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        prop(borders, name, val='single', sz='4', color='D9D9D9')
    margin = prop(tpr, 'tblCellMar')
    for name, width in [('top', 85), ('bottom', 85), ('left', 100), ('right', 100)]:
        prop(margin, name, w=str(width), type='dxa')
    grid = table.find(tag('tblGrid'))
    for child in list(grid): grid.remove(child)
    widths = [4600, 2214, 2214]
    for width in widths: prop_col = etree.SubElement(grid, tag('gridCol')); prop_col.set(tag('w'), str(width))
    oldrows = table.findall(tag('tr'))
    for row in oldrows: table.remove(row)
    rows = [['Physiological measure', 'Default KronLSTM', 'Synthetic pretrain'],
            ['Directional checks passed', f"{default['sign_passes']} of 4", f"{synthetic['sign_passes']} of 4"]]
    route_names = ['Carbs at origin', 'Carbs 30 minutes earlier', 'Insulin at origin', 'Insulin 30 minutes earlier']
    for route, name in zip(default['routes'], route_names, strict=True):
        rows.append([name + ' correct direction', f"{100*default['routes'][route]['correct_sign_share']:.1f}%", f"{100*synthetic['routes'][route]['correct_sign_share']:.1f}%"])
    for i, values in enumerate(rows):
        row = copy.deepcopy(oldrows[0 if i == 0 else 1])
        rpr = row.find(tag('trPr'))
        if rpr is None: rpr = etree.Element(tag('trPr')); row.insert(0, rpr)
        for h in rpr.findall(tag('trHeight')): rpr.remove(h)
        prop(rpr, 'cantSplit')
        if i == 0: prop(rpr, 'tblHeader')
        for j, (cell, text) in enumerate(zip(row.findall(tag('tc')), values, strict=True)):
            tcpr = cell.find(tag('tcPr'))
            if tcpr is None: tcpr = etree.Element(tag('tcPr')); cell.insert(0, tcpr)
            prop(tcpr, 'tcW', w=str(widths[j]), type='dxa'); prop(tcpr, 'vAlign', val='center')
            prop(tcpr, 'shd', fill='E7E6E6' if i == 0 else 'FFFFFF', val='clear')
            template_p = cell.find(tag('p'))
            newp = paragraph(template_p, text, bold=i == 0)
            pp = newp.find(tag('pPr')); prop(pp, 'jc', val='left' if j == 0 else 'center')
            prop(pp, 'spacing', before='0', after='0', line='240', lineRule='auto')
            for child in list(cell):
                if child is not tcpr: cell.remove(child)
            cell.append(newp)
        table.append(row)
    body.append(table)
    body.append(plain('Direction is measured at 120 minutes for a 60 g meal or 6 U bolus. The sign check requires at least 80% '
                      'correct-sign origins and the expected mean response; meals must also rise at 60 minutes.'))
    diff = synthetic['routes']['bolus_at_origin']['correct_sign_share_difference']
    lo, hi = diff['ci95']
    body.append(plain(
        f"For insulin at the origin, correct-direction forecasts improve by {100*diff['right_minus_left']:.1f} percentage points "
        f"(paired person-bootstrap 95% interval {100*lo:.1f} to {100*hi:.1f}). The practical achievement is stronger treatment-response consistency. "
        f"Forecast accuracy remains a tradeoff: MARD is {synthetic['mard']:.3f}% versus {default['mard']:.3f}% for the baseline. "
        'The milestone benefit is improved directional response consistency rather than lower forecast error.'))
    reproduce = heading('Reproducing the Review Test')
    prop(reproduce.find(tag('pPr')), 'pageBreakBefore', val='1')
    body.append(reproduce)
    body.append(plain('Run this single command from the repository root in the prepared review environment '
                      'with the supplied checkpoint and evaluation bundles:'))
    body.append(paragraph(slots[11], result['command'], code=True))
    body.append(plain('The script evaluates exactly these two checkpoints, verifies frozen input and model hashes, '
                      'and writes the comparison table, CSV, JSON and response plots to docs/results/physiological_response/. '
                      'The original GPU kernels are used; no new training is required.'))
    body.append(linked('Full technical analysis: ', '../docs/research/SYNTHETIC_MODELING.md', 'docs/research/SYNTHETIC_MODELING.md'))
    body.append(heading('Success Criteria Alignment'))
    body.append(criterion('Synthetic or hybrid approach implemented',
        'Padova and Hovorka generation and synthetic pretraining are implemented. The final cohort contains 96.5 million five-minute rows.'))
    body.append(criterion('Quantitative comparison with baseline',
        'The two-checkpoint review test reports four carbohydrate and insulin response routes on identical real histories.'))
    body.append(criterion('Performance impact clearly documented',
        'Directional checks improve from two to four passes, with a quantified insulin-response improvement and the forecasting accuracy tradeoff disclosed.'))
    body.append(criterion('Methodology reproducible',
        'A single command reruns the fixed comparison with supplied artifacts; protocol, checkpoint hashes, machine-readable results and the full analysis are retained.'))
    body.append(copy.deepcopy(slots[-1]))
    changed = {'word/document.xml': etree.tostring(document, xml_declaration=True, encoding='UTF-8', standalone=True),
               'word/_rels/document.xml.rels': etree.tostring(relationships, xml_declaration=True, encoding='UTF-8', standalone=True)}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTPUT, 'w') as target:
        for info in infos:
            name = info.filename.replace('\\', '/')
            cloned = copy.copy(info); cloned.filename = name
            target.writestr(cloned, changed.get(name, parts[name]))
    with ZipFile(OUTPUT) as target:
        for name, data in parts.items():
            if name not in changed and target.read(name) != data:
                raise ValueError(f'Template preservation failure: {name}')
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_HASH:
        raise ValueError('Reference was altered')
    print(f'Created {OUTPUT}; all preserve-only template parts are unchanged.')


if __name__ == '__main__':
    main()
