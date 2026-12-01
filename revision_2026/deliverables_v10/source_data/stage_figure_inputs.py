"""Stage the archived inputs referenced by the v19 R figure scripts."""
import csv
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
FOLLOWUP = REVISION / 'reanalysis_from_raw/23_three_forest_review_followup/run_20261126'


def main():
    archived = {
        'regional_rri.csv': REVISION / 'v9_work/regional/regional_rri.csv',
        'rri_final_comparison.csv': FOLLOWUP / '04_p0_pairs/rri_final_comparison.csv',
    }
    for name, source in archived.items():
        shutil.copyfile(source, HERE / name)

    # Same 1,380 rows and order as the archived severity chart input.
    fields = ['cohort', 'dnbr']
    with (HERE / 'v13_fire_event_geography.csv').open(encoding='utf-8-sig', newline='') as source:
        with (HERE / 'v16_fire_severity_input.csv').open('w', encoding='utf-8', newline='') as target:
            writer = csv.DictWriter(target, fields, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for row in csv.DictReader(source):
                writer.writerow({name: row[name] for name in fields})


if __name__ == '__main__':
    main()
