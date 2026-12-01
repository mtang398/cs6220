#!/usr/bin/env python3
"""Pair each original slide with its plain-English script, preserving PDF vectors."""
from pathlib import Path
import re

import fitz

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / 'docs/iterativecur-slides.pdf'
SCRIPT = ROOT / 'docs/iterativecur-presentation-script.txt'
OUTPUT = ROOT / 'docs/iterativecur-slides-with-script.pdf'
TARGET_SECONDS = [15, 20, 35, 90, 35, 60, 55, 45, 40, 25]


def main():
    source = SCRIPT.read_text(encoding='utf-8')
    headers = list(re.finditer(r'^Slide (\d+) \| (.+)$', source, flags=re.M))
    slides = fitz.open(SLIDES)
    if len(headers) != len(slides) or len(headers) != len(TARGET_SECONDS):
        raise ValueError('Each slide must have exactly one script and one timing guide.')
    doc = fitz.open()
    ink, muted, teal = (0.098, 0.204, 0.294), (0.376, 0.443, 0.486), (0, 0.498, 0.471)
    words = 0
    elapsed = 0
    for i, header in enumerate(headers):
        if int(header[1]) != i + 1:
            raise ValueError('Script sections must follow slide order.')
        end = headers[i + 1].start() if i + 1 < len(headers) else len(source)
        body = source[header.end():end].strip()
        words += len(body.split())
        page = doc.new_page(width=1190, height=842)
        page.insert_text((28, 43), f'{i + 1:02d}  {header[2]}', fontsize=23,
                         fontname='hebo', color=ink)
        page.insert_text((28, 72), 'CC-CUR | Presentation practice copy',
                         fontsize=11, color=muted)
        page.draw_line((28, 89), (1162, 89), color=(0.82, 0.87, 0.89), width=0.8)
        page.insert_text((28, 115), 'SLIDE', fontsize=10, fontname='hebo', color=teal)
        page.insert_text((730, 115), 'SCRIPT', fontsize=10, fontname='hebo', color=teal)
        rect = fitz.Rect(28, 137, 684, 506)
        page.show_pdf_page(rect, slides, i, keep_proportion=True)
        page.draw_rect(rect, color=(0.83, 0.87, 0.89), width=0.6)
        page.draw_line((707, 109), (707, 786), color=(0.86, 0.89, 0.90), width=0.8)
        remaining = page.insert_textbox(fitz.Rect(730, 136, 1162, 782), body,
                                        fontsize=15.5, lineheight=1.3,
                                        fontname='helv', color=ink)
        if remaining < 0:
            raise ValueError(f'Script does not fit on page {i + 1}: {remaining:.1f} pt')
        extracted = page.get_text(clip=fitz.Rect(729, 130, 1163, 783))
        if ' '.join(body.split()) != ' '.join(extracted.split()):
            raise ValueError(f'Script text was clipped on page {i + 1}')
        duration = TARGET_SECONDS[i]
        elapsed += duration
        page.insert_text((28, 545), f'Pacing guide: about {duration} seconds',
                         fontsize=12, fontname='hebo', color=ink)
        page.insert_text((28, 565), f'About {elapsed // 60}:{elapsed % 60:02d} elapsed after this slide',
                         fontsize=11, color=muted)
        page.insert_text((28, 812), 'CS 6220 | CC-CUR | Presentation script',
                         fontsize=9, color=muted)
        page.insert_text((1120, 812), f'{i + 1} / {len(slides)}', fontsize=10, color=muted)
    doc.set_metadata({'title': 'CC-CUR: Slides and Presentation Script',
                      'author': 'CS 6220 Course Project',
                      'subject': 'Original slides with a plain-English script alongside each slide'})
    doc.save(OUTPUT, garbage=4, deflate=True)
    print(f'{OUTPUT}: {len(doc)} pages, {words} spoken words; pacing guide {elapsed // 60}:{elapsed % 60:02d}')
    doc.close()
    slides.close()


if __name__ == '__main__':
    main()
