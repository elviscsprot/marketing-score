"""Download pinned UCI archive and extract only the named CSV without altering it."""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))

def check(raw, expected, label):
    observed = hashlib.sha256(raw).hexdigest()
    if observed != expected:
        raise ValueError(f'{label}: SHA-256 differs: {observed}; investigate before continuing')
    return raw

def main():
    destination = HERE / Path(M['csv_member']).name
    if destination.exists():
        check(destination.read_bytes(), M['csv_sha256'], 'Existing CSV')
        print('Verified existing CSV:', destination)
        return
    with urllib.request.urlopen(M['download_url'], timeout=60) as response:
        outer = response.read()
    check(outer, M['download_sha256'], 'Outer archive')
    with zipfile.ZipFile(io.BytesIO(outer)) as archive:
        inner = check(archive.read(M['archive_member']), M['archive_member_sha256'], 'Inner archive')
    with zipfile.ZipFile(io.BytesIO(inner)) as archive:
        content = check(archive.read(M['csv_member']), M['csv_sha256'], 'CSV')
    destination.write_bytes(content)
    print('Downloaded and verified:', destination)

if __name__ == '__main__':
    main()
