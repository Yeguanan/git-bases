"""Auditable harmonization of SEER size and grade without outcome-based decisions."""
import numpy as np
import pandas as pd

SIZE_RECODE='Tumor Size Over Time Recode (1988+)'
SIZE_CS='CS tumor size (2004-2015)'
SIZE_SUMMARY='Tumor Size Summary (2016+)'
GRADE_OLD='Grade Recode (thru 2017)'
GRADE_SUMMARY='Derived Summary Grade 2018 (2018+)'
GRADE_CLIN='Grade Clinical (2018+)'
GRADE_PATH='Grade Pathological (2018+)'
EXTRA_COLUMNS=[SIZE_CS,GRADE_CLIN,GRADE_PATH]


def harmonize(raw, d):
    y=d.year
    d['site_code']=raw['Primary Site'].map(lambda s: 'C'+s[:2]+'.'+s[2:] if len(s)==3 else s)
    # The official over-time variable already combines the era-specific size fields
    # and applies SEER plausibility recoding. Never overwrite an explicit unknown
    # or not-applicable code with a number from an uncleaned source field.
    d['size_recode_raw']=raw[SIZE_RECODE]
    d['size_cs_raw']=raw[SIZE_CS]
    d['size_summary_raw']=raw[SIZE_SUMMARY]
    era=raw[SIZE_CS].where(y.le(2015),raw[SIZE_SUMMARY])
    d['size_era_raw']=era
    selected=raw[SIZE_RECODE].copy()
    absent=selected.str.strip().isin(['','Blank(s)'])
    selected=selected.where(~absent,era)
    d['tumor_size_source']=np.where(absent,np.where(y.le(2015),SIZE_CS,SIZE_SUMMARY),SIZE_RECODE)
    d['tumor_size_raw']=selected
    num=pd.to_numeric(selected,errors='coerce')
    # Only exact positive measurements enter a continuous mm variable.
    # Special codes (including 000, 990, 991-995 and 998) remain nonnumeric.
    d['tumor_size_mm']=num.where(num.between(1,988) & ~num.eq(888))
    d['tumor_size_missing']=d.tumor_size_mm.isna().astype(int)
    d['tumor_size_status']=np.select([
        d.tumor_size_mm.notna(),selected.str.startswith('000'),selected.str.startswith('990'),
        selected.str.match(r'^99[1-5]'),selected.str.startswith('998'),
        selected.str.contains('Not Consistent|Not Applicable|^888$',case=False,regex=True),
        selected.str.contains('Unknown or size unreasonable',regex=False),
        selected.str.startswith('989')],
        ['Exact measurement','No mass/tumor found','Microscopic focus without measurement',
         'Interval-coded size','Site-specific description','Not applicable or inconsistent over time',
         'Unknown or unreasonable per SEER recode','Right-censored size'],default='Unknown')
    era_num=pd.to_numeric(era,errors='coerce')
    d['size_era_numeric_discordance']=era_num.between(1,988)&~era_num.eq(888)&(d.tumor_size_mm.isna()|era_num.ne(d.tumor_size_mm))
    # The 2018 summary is derived by SEER from clinical and pathological grades.
    # Retain both source fields for audit; do not take the maximum or create a
    # second analysis variable from them.
    d['grade_old_raw']=raw[GRADE_OLD]
    d['grade_summary_raw']=raw[GRADE_SUMMARY]
    d['grade_clinical_raw']=raw[GRADE_CLIN]
    d['grade_pathological_raw']=raw[GRADE_PATH]
    grade=raw[GRADE_OLD].where(y.le(2017),raw[GRADE_SUMMARY])
    d['grade_raw']=grade
    d['grade_source']=np.where(y.le(2017),GRADE_OLD,GRADE_SUMMARY)
    text=grade.str.lower()
    d['grade']=np.select([
      text.str.contains('undifferentiated|anaplastic|grade iv',regex=True),
      text.str.contains(r'category \(1\)|well differentiated',regex=True),
      text.str.contains(r'category \(2\)|moderately differentiated',regex=True),
      text.str.contains(r'category \(3\)|poorly differentiated',regex=True),
      text.eq('low grade'),text.eq('high grade'),
      text.str.contains('not applicable|b-cell|t-cell',regex=True)],
      ['G4','G1','G2','G3','Low grade (non-equivalent scale)','High grade (non-equivalent scale)','Not applicable'],default='Unknown')
    d['grade_status']=np.select([d.grade.eq('Unknown'),d.grade.eq('Not applicable'),d.grade.str.contains('non-equivalent')],['Unknown','Not applicable','Alternative grading scale'],default='Differentiation grade')
    d['grade'] = d['grade'].where(d['grade'].isin(['G1','G2','G3','G4']), 'Unknown/Other')
    return d
