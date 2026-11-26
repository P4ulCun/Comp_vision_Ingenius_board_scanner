"""Rebuild Documentatie_Tema1.pdf from docs/documentatie.html using Microsoft Edge headless."""

import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(ROOT, 'docs', 'documentatie.html')
PDF_PATH = os.path.join(ROOT, 'Documentatie_Tema1.pdf')
EDGE_PATH = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'

if not os.path.exists(EDGE_PATH):
    raise FileNotFoundError(f'Microsoft Edge not found at: {EDGE_PATH}')

uri = 'file:///' + HTML_PATH.replace('\\', '/')
with tempfile.TemporaryDirectory(prefix='edge_pdf_') as tmp_dir:
    profile_dir = os.path.join(tmp_dir, 'profile')
    tmp_pdf = os.path.join(tmp_dir, 'out.pdf')
    subprocess.run(
        [
            EDGE_PATH,
            '--headless',
            '--disable-gpu',
            '--no-pdf-header-footer',
            f'--user-data-dir={profile_dir}',
            f'--print-to-pdf={tmp_pdf}',
            uri,
        ],
        check=True,
    )
    if not os.path.exists(tmp_pdf):
        raise RuntimeError('Microsoft Edge did not write the PDF output.')
    os.replace(tmp_pdf, PDF_PATH)
print('Generated:', PDF_PATH)
