"""Package the verified version-two course and editable releases."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile


TEXT_SUFFIXES={'.py','.txt','.log','.json','.jsonl','.csv','.md','.tex','.svg','.sha256','.cls','.lock'}


def public_files(root):
    return sorted(p for p in Path(root).rglob('*') if p.is_file()
                  and not any(part.startswith('.') or part=='__pycache__' for part in p.parts))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def redact(path, data):
    if path.suffix not in TEXT_SUFFIXES:
        return data
    text=data.decode('utf-8')
    for local,replacement in ((str(Path.cwd()),'<project>'),(str(Path.home()),'<home>')):
        text=text.replace(local,replacement)
    return text.encode('utf-8')


def archive(destination, entries):
    manifest=[]
    temporary=destination.with_suffix('.zip.partial')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=5) as zipfile:
        for member,source in sorted(entries.items()):
            path=PurePosixPath(member)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Unsafe archive entry {member}')
            data=redact(source,source.read_bytes())
            manifest.append(f'{sha(data)}  {member}')
            zipfile.writestr(member,data)
        zipfile.writestr('SHA256SUMS.txt','\n'.join(manifest)+'\n')
    with ZipFile(temporary) as zipfile:
        corrupt=zipfile.testzip()
        if corrupt or set(zipfile.namelist())!=(set(entries)|{'SHA256SUMS.txt'}):
            raise ValueError(f'Archive structure or CRC invalid: {corrupt}')
        for line in manifest:
            expected,member=line.split('  ',1)
            if sha(zipfile.read(member))!=expected:
                raise ValueError(f'Archive digest mismatch: {member}')
    temporary.replace(destination)
    digest=sha(destination.read_bytes())
    destination.with_suffix('.zip.sha256').write_text(f'{digest}  {destination.name}\n')
    print(f'{destination}: {len(manifest)} verified entries plus manifest, SHA-256 {digest}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper',type=Path,required=True)
    parser.add_argument('--pdf',type=Path,required=True)
    args=parser.parse_args()
    out=Path('submission')
    validation=json.loads(Path('results/processed/v2/confirmatory/validation.json').read_text())
    sequence=json.loads(Path('results/processed/v2/sequence/validation.json').read_text())
    if (validation['validated_runs'],validation['phase_count'])!=(45,135):
        raise SystemExit('Original confirmatory evidence did not pass the release gate')
    if (sequence['validated'],sequence['phase_count'])!=(27,54) or sequence['missing']:
        raise SystemExit('Supplementary evidence did not pass the release gate')
    if not args.pdf.is_file():
        raise SystemExit('Verified manuscript PDF is missing')
    paper_assets={f'paper/{p.name}':p for p in args.paper.iterdir() if p.is_file()
                 and p.suffix in {'.tex','.cls','.bib','.pdf','.svg','.md'} and p.name not in
                 {'DEFENSE.md','SUBMISSION_CHECKLIST.md','manuscript.pdf'}}
    if 'paper/manuscript.tex' not in paper_assets:
        raise SystemExit('Editable manuscript root is missing')
    common={p:Path(p) for p in ('README.md','requirements.lock','research/v2/REPRODUCE_V2.md',
                               'research/v2/COMPLEXITY_APPENDIX.md')}
    source=dict(common)
    source['README.md']=Path('research/v2/README_SOURCE.md')
    for directory in ('configs','src','tests','experiments','figures','results'):
        source.update({p.as_posix():p for p in public_files(directory)
                       if p.name not in {'asset_fetch.log','dependency_install.log'}})
    for filename in ('audit_runs.py','audit_source.py','paper_tables.py','paper_figures.py','enhancement_audit.py','audit_sequence_independent.py'):
        path=Path('research')/filename
        source[path.as_posix()]=path
    selected_docs=('research/v2/BIBLIOGRAPHY_CHECK.md','research/v2/COURSE_COMPLIANCE.md','research/v2/FINAL_FINDINGS.md',
                   'research/v2/SEQUENCE_TECHNICAL_APPENDIX.pdf','research/v2/sequence_technical_appendix.tex',
                   'research/v2/sequence_table_rows.tex','research/v2/IEEEtran.cls')
    for name in selected_docs:
        path=Path(name)
        if not path.is_file(): raise SystemExit(f'Missing release document {path}')
        source[name]=path
    source['research/v2/TECHNICAL_AUDIT.md']=Path('coordination/TECHNICAL_AUDIT.md')
    source['research/ACADEMIC_WRITING_COMPLIANCE.md']=Path('research/v2/ACADEMIC_WRITING_RELEASE.md')
    for old,new in [('PROTOCOL.md','PROTOCOL.md'),('RUN_LOCK.md','CORE_PROTOCOL.md'),('RUN_LOCK_AC_AMENDMENT.md','CORE_POWER_AMENDMENT.md'),
                    ('EXPERIMENT_MANIFEST.md','EXPERIMENT_MANIFEST.md')]:
        source[f'protocol/{new}']=Path('coordination')/old
    pdf_target=out/'CSE303_GreenAI_v2.pdf'
    pdf_data=args.pdf.read_bytes()
    pdf_target.write_bytes(pdf_data)
    pdf_target.with_suffix('.pdf.sha256').write_text(f'{sha(pdf_data)}  {pdf_target.name}\n')
    archive(out/'CSE303_Source_and_Results_v2.zip',source)
    archive(out/'CSE303_Editable_v2.zip',{**paper_assets,'README.md':Path('research/v2/README_EDITABLE.md')})
    archive(out/'CSE303_Course_v2.zip',{**source,**paper_assets,pdf_target.name:pdf_target,'README.md':Path('research/v2/README_COURSE.md')})


if __name__=='__main__':
    main()
