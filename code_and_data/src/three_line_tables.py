# -*- coding: utf-8 -*-
"""Post-process docx: convert all tables to academic three-line-table style."""
import sys
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn('w:tcBorders'))
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders'); tcPr.append(tcBorders)
    for edge in ('top','bottom','left','right'):
        if edge in kwargs:
            tag = 'w:{}'.format(edge)
            el = tcBorders.find(qn(tag))
            if el is None:
                el = OxmlElement(tag); tcBorders.append(el)
            for k,v in kwargs[edge].items():
                el.set(qn('w:{}'.format(k)), str(v))

def three_line(doc, out):
    d = Document(doc)
    for tbl in d.tables:
        nrows = len(tbl.rows)
        if nrows == 0: continue
        for ri, row in enumerate(tbl.rows):
            for cell in row.cells:
                spec = {'left':{'val':'nil'}, 'right':{'val':'nil'},
                        'top':{'val':'nil'}, 'bottom':{'val':'nil'}}
                if ri == 0:
                    spec['top'] = {'val':'single','sz':12,'color':'000000'}
                    spec['bottom'] = {'val':'single','sz':6,'color':'000000'}
                if ri == nrows-1:
                    spec['bottom'] = {'val':'single','sz':12,'color':'000000'}
                set_cell_border(cell, **spec)
        # bold header row
        for cell in tbl.rows[0].cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    run.bold = True
    d.save(out)
    print('three-line styled:', out, '| tables:', len(d.tables))

if __name__ == '__main__':
    three_line(sys.argv[1], sys.argv[2])
