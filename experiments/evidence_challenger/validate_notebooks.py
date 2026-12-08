import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
parent=json.loads((ROOT/'notebooks/established_experiments/02_patient_level_split_AutoML.ipynb').read_text(encoding='utf-8-sig'))
canonical_sources={
    'challenger':ROOT/'experiments/evidence_challenger/pipeline.py',
    'timing':ROOT/'experiments/challenger/time_lgbm.py',
    'pilot':ROOT/'experiments/medbert/benchmark.py',
}
results=[]
for number in (1,2,3):
    path=next((ROOT/'notebooks/final_challenger').glob(f'{number:02d}_*.ipynb'))
    book=json.loads(path.read_text(encoding='utf8'))
    codes=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    for source in codes: ast.parse(source)
    setup=ast.parse(codes[0])
    sf=next(ast.literal_eval(n.value) for n in setup.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='sf_options' for t in n.targets))
    assert len(sf)==7 and not any(sf.values())
    source_cell=ast.parse(codes[2])
    sources=ast.literal_eval(source_cell.body[0].value)
    expected=ast.literal_eval(source_cell.body[1].value)
    assert hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()==expected
    assert sources=={name:source.read_text() for name,source in canonical_sources.items()}
    # Parent config, run identity and input loader must be copied exactly.
    assert book['cells'][1]['source']==parent['cells'][0]['source']
    assert book['cells'][2]['source']==parent['cells'][1]['source']
    inherited=ast.parse(codes[1])
    inherited_values={t.id:ast.literal_eval(n.value) for n in inherited.body if isinstance(n,ast.Assign)
        for t in n.targets if isinstance(t,ast.Name) and t.id in ('EMBEDDED_SOURCES','EMBEDDED_SOURCE_SHA256')}
    assert hashlib.sha256(json.dumps(inherited_values['EMBEDDED_SOURCES'],sort_keys=True).encode()).hexdigest()==inherited_values['EMBEDDED_SOURCE_SHA256']
    for value in inherited_values['EMBEDDED_SOURCES'].values(): ast.parse(value)
    for value in sources.values(): ast.parse(value)
    assert all(not c.get('outputs') and c.get('execution_count') is None for c in book['cells'])
    results.append(dict(notebook=path.name,code_cells=len(codes),sf_values_blank=True,
                        syntax='pass',embedded_hash='pass',source_matches_modules=True,
                        parent_configuration_and_loader_unchanged=True,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
receipt=dict(notebooks=results,local_tests='not run by this structural validator; see separate test receipt',
             private_databricks_run='not executed',clinical_uplift='not established')
Path(__file__).with_name('validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
