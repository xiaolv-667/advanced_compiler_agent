# -*- coding: utf-8 -*-
"""Resolve git conflict hunks in generated aggregate tables:
union both sides' records by op-name key, dedupe, sort by key."""
import re, sys

def split_hunks(lines):
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith('<<<<<<<'):
            head, other = [], []
            i += 1
            while i < len(lines) and not lines[i].startswith('======='):
                head.append(lines[i]); i += 1
            i += 1  # skip =======
            while i < len(lines) and not lines[i].startswith('>>>>>>>'):
                other.append(lines[i]); i += 1
            i += 1  # skip >>>>>>>
            out.append(('hunk', head, other))
        else:
            out.append(('line', lines[i]))
            i += 1
    return out

def op_key_of_row(line):
    m = re.match(r'^\|\s*([A-Za-z0-9_]+Op)\s*\|', line)
    return m.group(1) if m else None

def op_key_of_section(first_line):
    m = re.match(r'^###\s*([A-Za-z0-9_]+Op)\s*[（(]', first_line)
    return m.group(1) if m else None

def records_from(block, kind):
    if kind == 'row':
        recs = {}
        for ln in block:
            if ln.strip() == '':
                continue
            k = op_key_of_row(ln)
            if k:
                recs[k] = ln
        return recs
    else:  # section blocks: '### X（...）' + following non-### lines
        recs, cur_key, cur = {}, None, []
        for ln in block:
            k = op_key_of_section(ln)
            if k:
                if cur_key is not None:
                    recs[cur_key] = cur
                cur_key, cur = k, [ln]
            elif cur_key is not None:
                cur.append(ln)
        if cur_key is not None:
            recs[cur_key] = cur
        return recs

def resolve_file(path, kind):
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    parts = split_hunks(lines)
    result = []
    for p in parts:
        if p[0] == 'line':
            result.append(p[1])
        else:
            _, head, other = p
            recs = records_from(head, kind)
            recs_o = records_from(other, kind)
            for k, v in recs_o.items():
                if k in recs and recs[k] != v:
                    print(f'  [DIFF-{kind}] op {k}: keep pr-side version')
                recs[k] = v
            ordered = sorted(recs.items(), key=lambda kv: kv[0])
            for k, v in ordered:
                if kind == 'row':
                    result.append(v)
                else:
                    result.extend(v)
                    if v and v[-1] != '':
                        result.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(result))
    return len(parts)

for path, kind in [('01-验收总览/验收总表.md', 'row'),
                   ('01-验收总览/不达标汇总.md', 'section')]:
    n = resolve_file(path, kind)
    print(f'{path}: rebuilt, {n} parts')
print('done')
