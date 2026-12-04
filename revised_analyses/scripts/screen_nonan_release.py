#!/usr/bin/env python3
"""Apply the NONAN release's trial-quality fields to the paired-day analysis set."""
import os
from pathlib import Path
import pandas as pd

META = Path(os.environ.get('NONAN_METADATA_DIR', 'external_validation_data/nonan_figshare_27815034/subject_trial_characteristics'))
OUT = Path(__file__).resolve().parents[1] / 'outputs/nonan'
OUT.mkdir(parents=True, exist_ok=True)
FLAGS = ['healthy', 'full_trial', 'contacts', 'lower_body']
TARGET_DAYS = {'D01', 'D02'}
TARGET_TRIALS = {'T01', 'T02', 'T03'}
PREVIOUS_LOCAL = {'S135', 'S136', 'S138', 'S140', 'S142', 'S143', 'S145', 'S146', 'S154', 'S156'}

trials = pd.read_csv(META / 'Gaitprint_trial_characteristics.csv')
subjects = pd.read_csv(META / 'Gaitprint_subject_characteristics.csv')
target = trials[(trials.group == 'G03') & (trials.block == 'B01') &
                trials.day.isin(TARGET_DAYS) & trials.trial.isin(TARGET_TRIALS)].copy()
rows = []
for sid, group in target.groupby('id'):
    complete = len(group) == 6 and set(group.day) == TARGET_DAYS and set(group.trial) == TARGET_TRIALS
    failed = [flag for flag in FLAGS if not group[flag].eq(1).all()]
    if len(group) != 6:
        failed.append('six_target_trials_not_present')
    rows.append({'subject': sid, 'target_trial_rows': len(group), 'days_present': group.day.nunique(),
                 **{f'{flag}_passing_trials': int(group[flag].eq(1).sum()) for flag in FLAGS},
                 'eligible': bool(complete and not failed),
                 'failed_criteria': ';'.join(failed) if failed else '',
                 'available_before_selective_download': sid in PREVIOUS_LOCAL,
                 'age_years': subjects.loc[subjects.id.eq(sid), 'age'].iloc[0],
                 'gender': subjects.loc[subjects.id.eq(sid), 'gender'].iloc[0]})
screen = pd.DataFrame(rows).sort_values('subject')
if len(screen) != 41 or int(screen.eligible.sum()) != 29:
    raise RuntimeError(f'Unexpected screen: {len(screen)} participants, {screen.eligible.sum()} eligible')
screen.to_csv(OUT / 'nonan_eligibility_screen.csv', index=False)
screen.groupby(['eligible', 'available_before_selective_download']).size().rename('n').reset_index().to_csv(
    OUT / 'nonan_eligibility_flow.csv', index=False)
print(f'{len(screen)} screened; {int(screen.eligible.sum())} eligible; '
      f'{int((screen.eligible & screen.available_before_selective_download).sum())} originally local; '
      f'{int((screen.eligible & ~screen.available_before_selective_download).sum())} newly retrieved')
