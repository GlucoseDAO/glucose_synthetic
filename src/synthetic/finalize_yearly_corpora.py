"""Verify completed intermediate datasets and write the four-file delivery manifest."""
from pathlib import Path
import json,hashlib,shutil,importlib.metadata
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from synthetic.hovorka_hybrid.screen_v2 import save


def main():
    root=Path('data/output/yearly_intermediate_v1');datasets=[];all_exported_ids=set()
    for model in ('hovorka','padova'):
        folder=root/model
        for i in (1,2):
            report=json.loads((folder/f'{model}_year_{i}.json').read_text());audit=json.loads((folder/f'audit_{i}/result.json').read_text());path=Path(report['file'])
            with path.open('rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==report['sha256']
            verified=pl.scan_parquet(path).select(pl.len().alias('rows'),pl.col('id').n_unique().alias('users'),pl.col('CGM').is_finite().all().alias('finite_cgm'),pl.col('date').is_not_null().all().alias('dates_present'),pl.col('basal').is_finite().all().alias('finite_basal'),pl.col('bolus').is_finite().all().alias('finite_bolus'),pl.col('carbs').is_finite().all().alias('finite_carbs')).collect(engine='streaming').row(0,named=True)
            assert verified['rows']==report['rows'] and verified['users']==report['users'] and all(v for k,v in verified.items() if k not in ('rows','users'))
            parquet=pq.ParquetFile(path);id_column=parquet.schema_arrow.get_field_index('id');group_ids=[]
            for j in range(parquet.metadata.num_row_groups):
                stat=parquet.metadata.row_group(j).column(id_column).statistics
                assert stat is not None and stat.min==stat.max
                group_ids.append(stat.min)
            assert len(group_ids)==len(set(group_ids))==report['users']
            assert not all_exported_ids.intersection(group_ids)
            all_exported_ids.update(group_ids)
            parts=folder/f'replica_{i}_parts';records=[json.loads(p.read_text()) for p in parts.glob('*.json')]
            full=[r['id'] for r in records if r['retained_days']==365]
            for r in records:
                assert r['rows']==sum(b['days']*288 for b in r['blocks'] if b['kept'])
                for b in r['blocks']:
                    if b['kept']:assert b['numerical'] and b['plausible'] and b['repair']<=.001 and b['clip_or_limit']<=.01
            cohorts={}
            for r in records:
                if not r['rows']:continue
                key=r['parent']['clinical_profile'] if model=='hovorka' else r['person']['base_name'].split('#')[0]
                cohorts[key]=cohorts.get(key,0)+r['rows']
            record={**report,'file':str(path.resolve()),'replica':i,'model':model,'percent_train_rows':report['rows']/132772529*100,'size_bytes':path.stat().st_size,'verification':verified,'complete_year_user_ids':full,'retained_days_percentiles':audit['retained_day_percentiles'],'body_templates':audit['body_templates'],'clinical_contexts':audit['clinical_contexts'],'quarter_bin_gates':[q['gate'] for q in audit['quarter_block_checks']],'shape_precision_proxy':audit['shape']['median_precision_proxy'],'shape_coverage_proxy':audit['shape']['median_coverage_proxy'],'rows_by_reference_context':cohorts,'schema':{k:str(v) for k,v in pl.scan_parquet(path).collect_schema().items()}}
            record['variation']=audit['variation'];datasets.append(record)
        snapshot=folder/'source_snapshot';snapshot.mkdir(exist_ok=True)
        # A prior source snapshot may capture the equivalent pre-acceleration coordinator.
        for name in ('yearly_corpus.py','audit_yearly_corpus.py','finalize_yearly_corpora.py'):
            destination=snapshot/('final_'+name);shutil.copyfile(Path('src/synthetic')/name,destination)
        shutil.copyfile(Path('src/synthetic/uva_padova/compiled_callback.py'),snapshot/'compiled_callback.py')
        shutil.copyfile(Path('data/output/hovorka_hybrid_v3/manifest.json'),snapshot/'base_hovorka_manifest.json')
        for name in ('calibrated.py','model.py','population.py','year_probe.py'):
            shutil.copyfile(Path('src/synthetic/hovorka_hybrid')/name,snapshot/('hovorka_'+name))
        save(snapshot/'versions.json',{name:importlib.metadata.version(name) for name in ('numpy','scipy','polars','pyarrow','simglucose','numba')})
        save(snapshot/'hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob('*.py')})
    manifest={'objective':'Realism-first intermediate pretraining data, repeated virtual body types allowed','datasets':datasets,'total_rows':sum(r['rows'] for r in datasets),'train_rows':132772529,'total_percent_train_rows':sum(r['rows'] for r in datasets)/132772529*100,'calendar':'Each replica is a separate Jan-Dec 2021 cohort, not a second consecutive year','units':{'CGM':'mg/dL','basal':'U delivered per five minutes','bolus':'U','carbs':'reported g'},'quality':'Single continuous 372-day simulation per user; seven-day burn discarded; failing contiguous scored blocks removed with timestamps preserved. Partial years are explicit.','independence':'Replicas have independent calendars/IDs but share finite body templates and, for Hovorka, 16 calibration contexts. They are not independent clinical holdouts.','evaluation':'Development realism and exploratory embedding checks only. Forecasting utility unmeasured; validate on untouched real people.','input_features':'Four observed channels only; yearly meta and latent states are not learner covariates.'}
    save(root/'DATASETS.json',manifest);save(Path('docs/synthetic/YEARLY_INTERMEDIATE_DATASETS.json'),manifest)
    report_path=Path('docs/synthetic/YEARLY_INTERMEDIATE_DATASETS.md')
    table=['| Dataset | Retained rows | Users | Complete 365-day users | Broad checks | % of train rows |','|---|---:|---:|---:|---:|---:|']
    for r in datasets:
        relative=f"../../data/output/yearly_intermediate_v1/{r['model']}/{r['model']}_year_{r['replica']}.parquet"
        table.append(f"| [{r['model'].title()} {r['replica']}]({relative}) | {r['rows']:,} | {r['users']} | {r['complete_years']} | {r['gate']}/9 | {r['percent_train_rows']:.2f}% |")
    table.append(f"\nCombined: **{manifest['total_rows']:,} retained rows**, {manifest['total_percent_train_rows']:.2f}% of train.parquet by rows; only the four dynamic observed channels are generated.")
    text=report_path.read_text(encoding='utf-8');text=text.replace('<!-- DATASET_TABLE -->','\n'.join(table))
    audit_table=['| Dataset | Seasonal-bin checks | Daily-mean SD | Daily TAR SD | Between-user SD | Shape precision / coverage |','|---|---|---:|---:|---:|---:|']
    for r in datasets:
        v=r['variation'];audit_table.append(f"| {r['model'].title()} {r['replica']} | {' / '.join(str(x)+'/9' for x in r['quarter_bin_gates'])} | {v['within_daily_mean_sd']:.2f} | {v['within_daily_tar_sd']:.2f} | {v['between_user_mean_sd']:.2f} | {r['shape_precision_proxy']:.3f} / {r['shape_coverage_proxy']:.3f} |")
    text=text.replace('<!-- AUDIT_TABLE -->','\n'.join(audit_table));report_path.write_text(text,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[r['model'].title()+' '+str(r['replica']) for r in datasets]
    fig,ax=plt.subplots(figsize=(9,4.2));full=np.array([r['complete_years']*365*288 for r in datasets])/1e6;partial=np.array([r['rows'] for r in datasets])/1e6-full;removed=np.array([r['attempted_users']*365*288-r['rows'] for r in datasets])/1e6
    ax.bar(labels,full,label='Complete-year users',color='#188b78');ax.bar(labels,partial,bottom=full,label='Valid periods of partial years',color='#75b5cc');ax.bar(labels,removed,bottom=full+partial,label='Removed periods/users',color='#d9dce0');ax.set(ylabel='Million five-minute rows',title='Yearly simulation volume and retained quality data');ax.legend(fontsize=8);fig.tight_layout();fig.savefig('docs/synthetic/YEARLY_CORPUS_SIZE.png',dpi=170);plt.close(fig)
    keys=[r['metric'] for r in datasets[0]['gate_rows'] if r['key']];fig,ax=plt.subplots(figsize=(11,4.4));ax.axhspan(0,1,color='#e6f0ea',label='Real p10–p90 band')
    for i,r in enumerate(datasets):
        lookup={x['metric']:x for x in r['gate_rows']};y=[(lookup[k]['synthetic_median']-lookup[k]['real_p10'])/(lookup[k]['real_p90']-lookup[k]['real_p10']) for k in keys];ax.plot(np.arange(len(keys))+(i-1.5)*.06,y,'o-',lw=.8,label=labels[i])
    ax.set_xticks(np.arange(len(keys)),[k.replace('_','\n') for k in keys],fontsize=8);ax.set(ylabel='Position inside reference band',title='Nine cohort-median checks: development diagnostics, not forecast accuracy');ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.15);fig.tight_layout();fig.savefig('docs/synthetic/YEARLY_CORPUS_REALISM.png',dpi=170);plt.close(fig)
    print(json.dumps({'total_rows':manifest['total_rows'],'percent_train':manifest['total_percent_train_rows'],'files':[{'model':x['model'],'replica':x['replica'],'rows':x['rows'],'users':x['users'],'gate':x['gate']} for x in datasets]},indent=2))


if __name__=='__main__':main()
