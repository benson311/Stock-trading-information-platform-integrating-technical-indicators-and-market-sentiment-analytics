#!/usr/bin/env python3
"""
Markdown to PDF 渲染腳本 (使用 fpdf2)
支援繁體中文正確顯示 - 直接嵌入 PingFang 字體
"""

import markdown
import os
import sys
import re
from pathlib import Path
from fpdf import FPDF


class ReportPDF(FPDF):
    """自訂 PDF 類別，支援頁眉頁腳和中文字體"""

    def __init__(self):
        super().__init__(orientation='P', unit='mm', format='A4')
        self.set_auto_page_break(auto=True, margin=25)
        self.set_margins(25, 25, 25)
        
        # 註冊中文字體 (PingFang TC) - 必須在 add_page 之前
        font_path = '/tmp/PingFangTC.ttf'
        if os.path.exists(font_path):
            self.add_font('PingFang', '', font_path)
            self.add_font('PingFang', 'B', font_path)
            self.add_font('PingFang', 'I', font_path)
            self.add_font('PingFang', 'BI', font_path)
            self.font_family = 'PingFang'
        else:
            self.font_family = 'helvetica'
        
        # 顏色
        self.dark_blue = (44, 62, 80)
        self.accent_blue = (52, 152, 219)
        self.light_gray = (236, 240, 241)
        self.white = (255, 255, 255)
        self.dark_gray = (52, 73, 94)
        self.border_color = (189, 195, 199)
        
        self.add_page()
    
    def header(self):
        """頁眉"""
        self.set_y(15)
        self.set_font('PingFang', '', 8)
        self.set_text_color(102, 102, 102)
        self.cell(0, 5, '整合技術面分析與市場情緒之股票交易資訊平台 - 期中報告', align='C')
        self.ln(2)
        # 分隔線
        self.set_draw_color(*self.border_color)
        self.line(25, 23, self.w - 25, 23)
    
    def footer(self):
        """頁腳 - 頁碼"""
        self.set_y(-15)
        self.set_font('PingFang', '', 9)
        self.set_text_color(51, 51, 51)
        self.cell(0, 5, f'第 {self.page_no()} 頁', align='C')
    
    def cover_page(self):
        """封面頁"""
        self.add_page()
        self.set_y(60)
        
        # 標題
        self.set_font('PingFang', '', 26)
        self.set_text_color(*self.dark_blue)
        self.set_x(25)
        self.multi_cell(0, 12, '整合技術面分析與市場情緒之\n股票交易資訊平台', align='C')
        self.ln(15)
        
        # 副標題
        self.set_font('PingFang', '', 18)
        self.set_text_color(*self.dark_gray)
        self.cell(0, 8, '期中報告', align='C')
        self.ln(25)
        
        # 資訊
        self.set_font('PingFang', '', 13)
        self.set_text_color(127, 140, 141)
        info_lines = [
            '專案名稱：整合技術面分析與市場情緒之股票交易資訊平台',
            '學生：賴尚圻    學號：[您的學號]',
            '指導教師：鄭宏文',
            f'日期：{self._get_date()}',
            '課程：智慧創新整合實務',
        ]
        for line in info_lines:
            self.cell(0, 7, line, align='C')
            self.ln(2)
        
        self.ln(20)
        self.set_font('PingFang', '', 11)
        self.cell(0, 6, '智慧創新整合實務｜學生專案計畫期中報告', align='C')
    
    def _get_date(self):
        import datetime
        return datetime.datetime.now().strftime('%Y年%m月%d日')
    
    def h1(self, text):
        """一級標題"""
        self.ln(4)
        self.set_font('PingFang', '', 18)
        self.set_text_color(*self.dark_blue)
        self.cell(0, 10, text)
        self.ln(2)
        # 底線
        self.set_draw_color(*self.accent_blue)
        self.set_line_width(0.5)
        x_start = self.get_x()
        self.line(x_start, self.get_y(), self.w - 25, self.get_y())
        self.ln(6)
    
    def h2(self, text):
        """二級標題"""
        self.ln(4)
        self.set_font('PingFang', '', 14)
        self.set_text_color(*self.dark_blue)
        self.cell(0, 8, text)
        self.ln(4)
    
    def h3(self, text):
        """三級標題"""
        self.ln(3)
        self.set_font('PingFang', '', 12)
        self.set_text_color(*self.dark_gray)
        self.cell(0, 7, text)
        self.ln(3)
    
    def body(self, text):
        """普通段落"""
        self.set_font('PingFang', '', 10)
        self.set_text_color(*self.dark_blue)
        self.multi_cell(0, 5.5, text)
        self.ln(2)
    
    def bullet(self, text):
        """無序列表項"""
        self.set_font('PingFang', '', 10)
        self.set_text_color(*self.dark_blue)
        self.cell(5, 5.5, '•', align='L')
        self.multi_cell(0, 5.5, text)
        self.ln(1)
    
    def table(self, rows):
        """繪製表格"""
        if not rows:
            return
        
        col_count = len(rows[0])
        page_width = self.w - 2 * 25  # 可用寬度
        col_widths = [page_width / col_count] * col_count
        row_height = 6
        
        # 表頭
        self.set_font('PingFang', 'B', 9)
        self.set_fill_color(*self.dark_blue)
        self.set_text_color(*self.white)
        for i, cell in enumerate(rows[0]):
            self.cell(col_widths[i], row_height, str(cell), border=1, align='L', fill=True)
        self.ln(row_height)
        
        # 數據行
        self.set_font('PingFang', '', 9)
        self.set_text_color(*self.dark_blue)
        for r_idx, row in enumerate(rows[1:], 1):
            if r_idx % 2 == 0:
                self.set_fill_color(*self.light_gray)
            else:
                self.set_fill_color(*self.white)
            for c_idx, cell in enumerate(row):
                self.cell(col_widths[c_idx], row_height, str(cell), border=1, align='L', fill=True)
            self.ln(row_height)
        self.ln(4)


def parse_markdown_simple(md_text):
    """簡單的 Markdown 解析器 - 回傳區塊列表"""
    blocks = []
    lines = md_text.split('\n')
    i = 0
    n = len(lines)
    
    while i < n:
        line = lines[i]
        stripped = line.strip()
        
        if not stripped:
            blocks.append(('blank',))
            i += 1
            continue
        
        # 水平線
        if stripped in ('---', '***', '___'):
            blocks.append(('hr',))
            i += 1
            continue
        
        # 標題
        m = re.match(r'^(#{1,4})\s+(.+)$', stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2)
            blocks.append(('heading', level, text))
            i += 1
            continue
        
        # 無序列表
        if stripped.startswith('- '):
            items = []
            while i < n and lines[i].strip().startswith('- '):
                items.append(lines[i].strip()[2:])
                i += 1
            blocks.append(('bullet_list', items))
            continue
        
        # 有序列表
        m = re.match(r'^(\d+)\.\s+(.+)$', stripped)
        if m:
            items = []
            count = int(m.group(1))
            while i < n:
                s = lines[i].strip()
                mm = re.match(rf'^{count}\.\s+(.+)$', s)
                if mm:
                    items.append(mm.group(1))
                    count += 1
                    i += 1
                else:
                    break
            blocks.append(('numbered_list', items))
            continue
        
        # 表格
        if '|' in stripped:
            table_rows = []
            while i < n and '|' in lines[i].strip():
                s = lines[i].strip()
                cells = [c.strip() for c in s.split('|') if c.strip()]
                if cells and all(set(c) <= set('-: ') for c in cells):
                    i += 1
                    continue
                table_rows.append(cells)
                i += 1
            if table_rows:
                blocks.append(('table', table_rows))
            continue
        
        # 普通段落
        blocks.append(('paragraph', stripped))
        i += 1
    
    return blocks


def render_markdown_to_pdf(md_path: str, pdf_path: str, title: str = "期中報告"):
    """將 Markdown 檔案渲染為 PDF"""
    
    with open(md_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    pdf = ReportPDF()
    pdf.cover_page()
    
    blocks = parse_markdown_simple(md_content)
    
    for block in blocks:
        btype = block[0]
        
        if btype == 'blank':
            pdf.ln(2)
        
        elif btype == 'hr':
            pdf.ln(2)
            pdf.set_draw_color(*pdf.border_color)
            pdf.line(25, pdf.get_y(), pdf.w - 25, pdf.get_y())
            pdf.ln(4)
        
        elif btype == 'heading':
            level, text = block[1], block[2]
            if level == 1:
                pdf.h1(text)
            elif level == 2:
                pdf.h2(text)
            else:
                pdf.h3(text)
        
        elif btype == 'bullet_list':
            for item in block[1]:
                pdf.bullet(item)
        
        elif btype == 'numbered_list':
            for item in block[1]:
                pdf.bullet(item)
        
        elif btype == 'table':
            pdf.table(block[1])
        
        elif btype == 'paragraph':
            pdf.body(block[1])
    
    pdf.output(pdf_path)
    print(f"✅ PDF 已生成: {pdf_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Markdown to PDF 渲染器 (fpdf2)")
    parser.add_argument("input", help="輸入 Markdown 檔案路徑")
    parser.add_argument("-o", "--output", help="輸出 PDF 檔案路徑")
    parser.add_argument("-t", "--title", default="期中報告", help="文件標題")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ 找不到輸入檔案: {input_path}")
        sys.exit(1)
    
    output_path = Path(args.output) if args.output else input_path.with_suffix('.pdf')
    
    try:
        render_markdown_to_pdf(str(input_path), str(output_path), args.title)
    except Exception as e:
        print(f"❌ 渲染失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)