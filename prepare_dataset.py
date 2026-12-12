"""Prepare and verify analysis-ready datasets before any model fitting.
Run: python prepare_dataset.py
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import reanalyze as analysis

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'cleaned_data'
OUT.mkdir(exist_ok=True)

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def save(df,name):
 df.rename(columns={'stage':'TNM分期','stage_source':'TNM_version_source','stage_raw':'TNM_original_value'}).to_csv(OUT/name,index=False,encoding='utf-8-sig')

def main():
 previous_path=ROOT/'data/processed_with_stage_source.csv'
 previous=pd.read_csv(previous_path,low_memory=False) if previous_path.exists() else None
 d=analysis.prepare()
 assert d.record_id.is_unique and len(d)==78569
 assert d.site_code.str.startswith('C15.').all()
 assert set(d.grade)=={'G1','G2','G3','G4','Unknown/Other'}
 assert set(d.stage)<= {'I','II','III','IV','Unknown'}
 base=d.loc[d.base_eligible].copy()
 assert base.year.between(2004,2022).all()
 assert base.survival_days.notna().all() and base.survival_days.ge(0).all()
 assert base.survival_flag.str.startswith('Complete dates').all()
 assert base.tumor_size_mm.dropna().between(1,988).all()
 save(d,'all_records_with_exclusion_flags.csv')
 save(base,'cleaned_eligible_cohort.csv')
 all_exclusions=[c for c in d if c.startswith('exclusion_')]
 d['first_exclusion_reason']='Included'
 for c in reversed(all_exclusions):d.loc[d[c],'first_exclusion_reason']=c
 save(d[['record_id','year','site_code','base_eligible','first_exclusion_reason']+all_exclusions],'exclusion_audit.csv')
 sensitivity=d.loc[~d[[c for c in all_exclusions if c!='exclusion_prior_primary']].any(axis=1)].copy()
 save(sensitivity,'sensitivity_prior_primaries_included.csv')
 summary={'source_records':len(d),'base_eligible':len(base),'prior_primary_sensitivity':len(sensitivity),'endpoints':{}}
 missing=[];annual=[]
 for horizon in (30,60):
  keep=~(base.vital.eq('Alive')&base.survival_days.lt(horizon))
  a=base.loc[keep].copy()
  a['event']=(a.vital.eq('Dead')&a.survival_days.le(horizon)).astype(int)
  from split_design import assign_split
  a=assign_split(a)
  save(a,f'analysis_{horizon}d_full.csv')
  a.to_csv(analysis.DATA/f'analysis_{horizon}d_full.csv',index=False,encoding='utf-8-sig')
  a[['record_id','year','stage','stage_source','event','split','survival_days','survival_flag']].to_csv(analysis.DATA/f'analytic_{horizon}d.csv',index=False)
  groups=a.groupby('split').event.agg(['size','sum','mean']).reset_index()
  groups.to_csv(OUT/f'cohort_counts_{horizon}d.csv',index=False,encoding='utf-8-sig')
  summary['endpoints'][str(horizon)]={'n':len(a),'deaths':int(a.event.sum()),'short_followup_excluded':int((~keep).sum()),'groups':groups.to_dict('records')}
  for year,group in base.loc[~keep].groupby('year'):annual.append({'horizon_days':horizon,'year':int(year),'excluded_alive_short_followup':len(group)})
  for field in analysis.FEATURES:
   for split,part in a.groupby('split'):
    unknown=part[field].isna()|part[field].astype(str).str.lower().isin(['unknown','gx/unknown','unknown/other'])
    missing.append({'horizon_days':horizon,'split':split,'variable':'TNM分期' if field=='stage' else field,'n':len(part),'unknown_or_missing_n':int(unknown.sum()),'unknown_or_missing_pct':round(100*unknown.mean(),3),'handling':'Training-fitted median for continuous measurements' if field in ['age','tumor_size_mm'] else 'Explicit categorical level; no mode imputation'})
 pd.DataFrame(missing).to_csv(OUT/'missingness_by_endpoint_and_split.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(annual).to_csv(OUT/'short_followup_exclusions_by_year.csv',index=False,encoding='utf-8-sig')
 # Correct row IDs are one-based record sequence numbers, matching reanalyze.py.
 if previous is None: previous=d.copy()
 compare=d[['record_id','base_eligible','tumor_size_mm','grade']].merge(previous[['record_id','tumor_size_mm','grade']],on='record_id',suffixes=('_current','_previous'),validate='one_to_one')
 changed=~(compare.tumor_size_mm_current.eq(compare.tumor_size_mm_previous)|(compare.tumor_size_mm_current.isna()&compare.tumor_size_mm_previous.isna()))|compare.grade_current.ne(compare.grade_previous)
 compare.loc[changed].to_csv(OUT/'changes_from_previous_processing.csv',index=False,encoding='utf-8-sig')
 summary['records_with_size_or_grade_change']=int(changed.sum())
 summary['eligible_records_with_size_or_grade_change']=int((changed&compare.base_eligible).sum())
 save(d.loc[d.size_era_numeric_discordance,['record_id','year','base_eligible','size_recode_raw','size_era_raw','tumor_size_mm','tumor_size_status']],'size_discordance_audit.csv')
 pd.crosstab(base.grade_source,base.grade).to_csv(OUT/'grade_by_source.csv',encoding='utf-8-sig')
 pd.crosstab(base.year,base.stage).to_csv(OUT/'TNM_stage_by_year.csv',encoding='utf-8-sig')
 base.groupby(['site_code','site'],dropna=False).size().reset_index(name='n').to_csv(OUT/'anatomic_site_counts.csv',index=False,encoding='utf-8-sig')
 base.loc[base.histology.eq('Other histology')].groupby(['histology_code','neuroendocrine_smallcell']).size().reset_index(name='n').to_csv(OUT/'other_histology_inventory.csv',index=False,encoding='utf-8-sig')
 fields=[]
 for col in d:
  fields.append({'column':'TNM分期' if col=='stage' else 'TNM_version_source' if col=='stage_source' else 'TNM_original_value' if col=='stage_raw' else col,'dtype':str(d[col].dtype),'role':'audit_only' if col.endswith('_raw') or col.startswith('exclusion_') or col in ['T','N','M','record_id'] else 'analysis_or_audit','nonmissing_n':int(d[col].notna().sum())})
 pd.DataFrame(fields).to_csv(OUT/'data_dictionary.csv',index=False,encoding='utf-8-sig')
 manifest={'source_sha256':sha(analysis.SOURCE),'scripts':{p:sha(ROOT/p) for p in ['harmonize_fields.py','prepare_dataset.py','reanalyze.py']},'seed':analysis.SEED,'summary':summary,'checks':'All assertions passed; no models fitted by this script.'}
 (OUT/'validation_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
 (OUT/'README_数据说明.md').write_text('''# 整理后的食管癌分析数据

本目录为重新核对的数据。2023年诊断病例从所有主分析及敏感性分析队列中排除，全部2004–2022年患者按结局分层随机7:3拆分为训练集与验证集；仅原始审计文件保留2023年记录及其排除标记。原始CSV未改动；本步骤不训练模型。

- `analysis_30d_full.csv`、`analysis_60d_full.csv`：对应结局完整分析数据。
- `cleaned_eligible_cohort.csv`：基础纳入队列，尚未按结局排除存活但随访不足者。
- `all_records_with_exclusion_flags.csv`：全部记录和排除标记，不可全部直接建模。
- `sensitivity_prior_primaries_included.csv`：仅放宽非首发肿瘤排除条件的敏感性分析候选队列，仍需按预测时限筛选。

TNM分期按年份优先选用相应版本，2010–2015年在第7版无法得到宽分期而第6版有效时回退；合并为I、II、III、IV、Unknown，不转换成统一第8版。来源、原值、T/N/M保留供核查，预测模型不同时输入TNM总分期及其组成项。

肿瘤大小使用SEER官方跨年代重编码字段作为优先来源，该字段已综合2004–2015年CS大小和2016年后的汇总大小并处理异常值。仅在跨年代字段确实空白时读取对应年代字段；官方已标记的未知、不适用或异常不被原始数字覆盖。连续变量单位为毫米，无精确测量的特殊代码保留在状态列，不当作990、998、999毫米。

grade在2017年及以前读取Grade Recode，2018年起读取Derived Summary Grade；后者由SEER综合临床及病理grade。G1/G2/G3/G4分别保留，其余全部合并为Unknown/Other，包括低/高级别其他体系、不适用和未知；最终为五组。原始临床和病理字段仅用于审计。

全部C15.0–C15.5、C15.8、C15.9均可纳入。C15.2为腹段食管，不是食管胃交界部；C15.1为胸段未特指，不能强行归入上中下段。C16.0不在本次导出范围。

`record_id`为原始CSV数据行的1起始序号，不是SEER患者ID。`event`为所列时限内死亡；`split`为training（训练集70%）或validation（验证集30%），训练集70%、验证集30%，各结局分别按event分层，random_state=20261117。生存天数使用原始Survival Days，不由月份换算。生存月数保留供核查，完整日期缺失及生存时间不明者排除。

模型输入的缺失测量仍为空值，不能在拆分前用全队列插补；训练流程内拟合预处理。类别未知保留为类别，不进行众数插补。大于等于90岁的年龄按原始90+顶端编码保留为90，无法恢复真实年龄。

官方依据：SEER November 2025数据说明第20页（grade）、第30页（CS大小）、第78页（生存天数）、第95页（跨年代大小及大小汇总）。
https://seer.cancer.gov/data-software/documentation/seerstat/nov2025/TextData.FileDescription-nov2025.pdf

复现：在上级目录运行 `python prepare_dataset.py`。依赖见代码；`validation_manifest.json`记录源数据和清理脚本SHA256及人数。运行run_all.py可使用本数据重跑模型并更新手稿。
''',encoding='utf-8-sig')
 print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
