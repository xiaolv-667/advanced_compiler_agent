"""Summarize saved KDA samples; no device access or new measurements."""

import csv
import json
import statistics
import sys
from pathlib import Path

PEAK_FLOPS = 378.4704e12
PEAK_BYTES = 1.6e12


def main():
    run = Path(sys.argv[1])
    rows = [json.loads(x) for x in (run / 'results.jsonl').read_text().splitlines() if x]
    if any(r['status'] != 'measured' for r in rows):
        raise SystemExit('Incomplete measurement; failed rows remain in results.jsonl')
    table = []
    summary = {'cases': len(rows), 'peak_flops_s': PEAK_FLOPS, 'bandwidth_reference_bytes_s': PEAK_BYTES,
               'peak_source': 'Retained 950PR model: 28 Cube * 8192 FLOP/cycle * 1.65 GHz; bandwidth optimistic, not calibrated',
               'mbu_scope': 'logical device inputs + outputs, each once; CPU offsets/workspace excluded; not physical HBM utilization',
               'versions': {}}
    for tag in ['baseline', 'c13b']:
        total_f = total_d = total_ms = 0
        for row in rows:
            values = row['implementations'][tag]['samples_ms']
            ms = statistics.median(values)
            f, d = row['flops'], row['logical_device_bytes']
            total_f += f; total_d += d; total_ms += ms
            table.append({'case_id': row['case_id'], 'version': tag, 'median_ms': ms,
                          'min_ms': min(values), 'max_ms': max(values), 'samples': len(values),
                          'flops': f, 'logical_device_bytes': d,
                          'mfu': f / (PEAK_FLOPS * ms / 1000), 'mbu_logical': d / (PEAK_BYTES * ms / 1000)})
        summary['versions'][tag] = {'total_median_ms': total_ms, 'flops': total_f, 'logical_device_bytes': total_d,
                                    'mfu': total_f / (PEAK_FLOPS * total_ms / 1000),
                                    'mbu_logical': total_d / (PEAK_BYTES * total_ms / 1000)}
    summary['baseline_over_c13b'] = summary['versions']['baseline']['total_median_ms'] / summary['versions']['c13b']['total_median_ms']
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (run / 'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys()); writer.writeheader(); writer.writerows(table)
    if len(rows) == 28:
        result = {**summary, 'measurement': json.loads((run / 'result.json').read_text()),
                  'run_directory': str(run.resolve())}
        Path(__file__).with_name('result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
