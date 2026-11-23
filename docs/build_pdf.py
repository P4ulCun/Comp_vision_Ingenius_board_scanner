"""Rebuild Documentatie_Tema1.pdf from docs/documentatie.html using Microsoft Edge headless."""

import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(ROOT, 'docs', 'documentatie.html')
PDF_PATH = os.path.join(ROOT, 'Documentatie_Tema1.pdf')
EDGE_PATH = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'

if not os.path.exists(EDGE_PATH):
    raise FileNotFoundError('Microsoft Edge not found at: %s' % EDGE_PATH)

uri = 'file:///' + HTML_PATH.replace('\\', '/')
subprocess.run(
    [
        EDGE_PATH,
        '--headless',
        '--disable-gpu',
        '--no-pdf-header-footer',
        '--print-to-pdf=%s' % PDF_PATH,
        uri,
    ],
    check=True,
)
print('Generated:', PDF_PATH)
