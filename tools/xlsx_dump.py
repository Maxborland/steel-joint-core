import io, re, sys, zipfile
import xml.etree.ElementTree as ET

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
outer = zipfile.ZipFile(sys.argv[1])
mode = sys.argv[2]
out = sys.stdout.buffer


def w(s):
    out.write((s + '\n').encode('utf-8'))


if mode == 'docx':
    d = zipfile.ZipFile(io.BytesIO(outer.read(sys.argv[3])))
    xml = d.read('word/document.xml').decode('utf-8')
    xml = re.sub(r'</w:p>', '\n', xml)
    xml = re.sub(r'</w:tc>', ' | ', xml)
    w(re.sub(r'<[^>]+>', '', xml))
    w('MEDIA: ' + ', '.join(n for n in d.namelist() if 'media' in n))
    sys.exit()

x = zipfile.ZipFile(io.BytesIO(outer.read(sys.argv[3])))
shared = []
if 'xl/sharedStrings.xml' in x.namelist():
    for si in ET.fromstring(x.read('xl/sharedStrings.xml')).findall('m:si', NS):
        shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
wb = ET.fromstring(x.read('xl/workbook.xml'))
names = [s.get('name') for s in wb.find('m:sheets', NS)]
w('SHEETS: %s' % names)
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 6
sheets = sorted(n for n in x.namelist() if re.match(r'xl/worksheets/sheet\d+\.xml', n))
for idx, sn in enumerate(sheets):
    rows = ET.fromstring(x.read(sn)).find('m:sheetData', NS).findall('m:row', NS)
    w('--- %s (%s): %d rows' % (sn, names[idx] if idx < len(names) else '?', len(rows)))
    for r in rows[:limit]:
        cells = []
        for c in r.findall('m:c', NS):
            v = c.find('m:v', NS)
            t = c.get('t')
            if t == 's' and v is not None:
                val = shared[int(v.text)]
            elif t == 'inlineStr':
                val = ''.join(tt.text or '' for tt in c.iter('{%s}t' % NS['m']))
            else:
                val = v.text if v is not None else ''
            if mode == 'head' and re.fullmatch(r'-?\d+\.\d{4,}', val or ''):
                val = '%.4g' % float(val)
            cells.append(val)
        w('\t'.join(cells))
