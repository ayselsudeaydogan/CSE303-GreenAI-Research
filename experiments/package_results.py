"""Build and verify the source-and-evidence attachment for the CSE303 course."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOTS = ('configs', 'src', 'tests', 'experiments', 'results', 'figures', 'research')
INDIVIDUAL = ('README.md', 'requirements.lock', 'AGENTS.md', 'CODEX_PROMPT.md', 'WORK_PROMPT.md',
              'coordination/PROTOCOL.md', 'coordination/RUN_LOCK.md',
              'coordination/RUN_LOCK_AC_AMENDMENT.md', 'coordination/RESULTS_HANDOFF.md')


def include(path):
    return path.is_file() and not any(part.startswith('.') or part == '__pycache__' for part in path.parts)


def main():
    outcome = json.loads(Path('results/processed/validation.json').read_text())
    if not outcome['expected_runs'] == outcome['validated_runs'] == 45 or outcome['missing']:
        raise SystemExit('A complete, validated core is required before creating the source archive')
    if not Path('coordination/RESULTS_HANDOFF.md').exists():
        raise SystemExit('Complete the results handoff before packaging the study')
    paths = {Path(name) for name in INDIVIDUAL}
    for root in ROOTS:
        paths.update(path for path in Path(root).rglob('*') if include(path))
    local_paths = ((str(Path.cwd()), '<project>'), (str(Path.home()), '<home>'))
    text_suffixes = {'.md', '.txt', '.log', '.json', '.jsonl', '.csv', '.py'}
    sanitized = []
    target = Path('submission/CSE303_Source_and_Results.zip')
    temp = target.with_suffix('.zip.partial')
    with ZipFile(temp, 'w', ZIP_DEFLATED, compresslevel=5) as file:
        for path in sorted(paths):
            if path.suffix in text_suffixes:
                original = path.read_text()
                content = original
                for source, replacement in local_paths:
                    content = content.replace(source, replacement)
                if content != original:
                    file.writestr(path.as_posix(), content)
                    sanitized.append(path.as_posix())
                    continue
            file.write(path, arcname=path.as_posix())
        file.writestr('ARCHIVE_NOTES.txt', 'Original logs remain in the local workspace.\n'
                      'Absolute local path prefixes were redacted in these archive members.\n'
                      + '\n'.join(sanitized) + '\n')
    with ZipFile(temp) as file:
        corrupt = file.testzip()
        if corrupt or set(file.namelist()) != ({path.as_posix() for path in paths} | {'ARCHIVE_NOTES.txt'}):
            raise SystemExit(f'Archive failed integrity check: {corrupt}')
    temp.replace(target)
    with target.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    checksum = target.with_suffix('.zip.sha256')
    checksum.write_text(f'{digest}  {target.name}\n')
    print(f'{target}: {len(paths) + 1} verified members, {target.stat().st_size:,} bytes, sha256 {digest}')


if __name__ == '__main__':
    main()
