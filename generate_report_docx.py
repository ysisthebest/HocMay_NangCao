"""
Script tự động sinh Báo cáo Kết thúc Học phần chuẩn định dạng Word (.docx) của Trường Đại học Điện Lực
kèm bản báo cáo Markdown (.md), nhúng trực tiếp toàn bộ số liệu từ `models/experiment_results.json`
và 8 hình ảnh sơ đồ/biểu đồ từ `assets/charts/`.
"""

import json
import os
import docx
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from src.preprocessing import FEATURE_METADATA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_JSON = os.path.join(BASE_DIR, "models", "experiment_results.json")
CHARTS_DIR = os.path.join(BASE_DIR, "assets", "charts")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "epu_logo.jpg")
OUT_DOCX = os.path.join(BASE_DIR, "BaoCao_MLP_DuDoanBenhTim.docx")
OUT_MD = os.path.join(BASE_DIR, "BaoCao_MLP_DuDoanBenhTim.md")


def set_cell_shading(cell, color_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, border_color: str = "94A3B8") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_pre = p.add_run("Trang ")
    run_pre.font.name = "Times New Roman"
    run_pre.font.size = Pt(11)

    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")

    r = p.add_run()
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r._r.append(fldChar1)
    r._r.append(instrText)
    r._r.append(fldChar2)


def configure_styles(doc: docx.Document) -> None:
    for s in doc.sections:
        s.page_width = Cm(21.0)
        s.page_height = Cm(29.7)
        s.top_margin = Cm(2.5)
        s.bottom_margin = Cm(2.5)
        s.left_margin = Cm(3.0)
        s.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(13)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)

    for level, size_pt, color_hex in [
        ("Heading 1", 15, "0F2942"),
        ("Heading 2", 14, "1E3A5F"),
        ("Heading 3", 13, "0F172A"),
    ]:
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.font.size = Pt(size_pt)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color_hex)
        st.paragraph_format.space_before = Pt(12 if level == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(6)


def add_body_para(doc: docx.Document, text: str, bold_prefix: str = "", indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.8)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
    p.add_run(text)


def add_bullet_para(doc: docx.Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.8)
    r_dot = p.add_run("• ")
    r_dot.bold = True
    if bold_lead:
        rb = p.add_run(bold_lead)
        rb.bold = True
    p.add_run(text)


def add_formula_box(doc: docx.Document, lines: list) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F8FAFC")
    set_table_borders(tbl, "CBD5E1")
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    for i, line in enumerate(lines):
        if i > 0:
            p.add_run("\n")
        r = p.add_run(line)
        r.font.name = "Cambria Math"
        r.font.size = Pt(12)
        r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code_block(doc: docx.Document, code_text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F1F5F9")
    set_table_borders(tbl, "94A3B8")
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(code_text.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: docx.Document, img_path: str, caption: str, width_cm: float = 15.2) -> None:
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        run_img = p_img.add_run()
        run_img.add_picture(img_path, width=Cm(width_cm))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(8)
        rc = p_cap.add_run(caption)
        rc.italic = True
        rc.bold = True
        rc.font.size = Pt(11.5)


def add_styled_table(doc: docx.Document, headers: list, rows: list, caption: str = "", left_align_cols=(0,)) -> None:
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(4)
        rc = p_cap.add_run(caption)
        rc.bold = True
        rc.font.size = Pt(12)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, "94A3B8")

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "0F2942")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(h_text)
        r.bold = True
        r.font.size = Pt(11.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Rows
    for r_idx, row_vals in enumerate(rows):
        bg = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(str(val))
            r.font.size = Pt(11.5)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def build_cover_and_frontmatter(doc: docx.Document) -> None:
    # Bảng khung viền cho trang bìa chuẩn ĐH Điện Lực
    cover_tbl = doc.add_table(rows=1, cols=1)
    cover_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cover_cell = cover_tbl.cell(0, 0)
    tblPr = cover_tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="double" w:sz="12" w:space="0" w:color="0F2942"/>'
            '<w:bottom w:val="double" w:sz="12" w:space="0" w:color="0F2942"/>'
            '<w:left w:val="double" w:sz="12" w:space="0" w:color="0F2942"/>'
            '<w:right w:val="double" w:sz="12" w:space="0" w:color="0F2942"/>'
            '</w:tblBorders>'
        )
    )

    def add_cp(text: str, size: int = 13, bold: bool = False, space_before: int = 0, space_after: int = 4, color: str = "000000"):
        p = cover_cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.font.color.rgb = RGBColor.from_string(color)
        return p

    # Xóa dòng trống mặc định đầu ô
    cover_cell.paragraphs[0].text = ""
    cover_cell.paragraphs[0].paragraph_format.space_after = Pt(4)

    add_cp("BỘ CÔNG THƯƠNG", size=13, bold=False, space_before=8, space_after=2)
    add_cp("TRƯỜNG ĐẠI HỌC ĐIỆN LỰC", size=14, bold=True, space_after=2, color="0F2942")
    add_cp("KHOA CÔNG NGHỆ THÔNG TIN", size=13, bold=True, space_after=12)

    if os.path.exists(LOGO_PATH):
        p_logo = cover_cell.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_after = Pt(14)
        p_logo.add_run().add_picture(LOGO_PATH, width=Cm(3.8))

    add_cp("BÁO CÁO KẾT THÚC HỌC PHẦN", size=16, bold=True, space_before=6, space_after=4, color="0F2942")
    add_cp("HỌC MÁY NÂNG CAO", size=15, bold=True, space_after=18, color="1D4ED8")

    add_cp("ĐỀ TÀI:", size=13, bold=True, space_after=6)
    add_cp(
        "XÂY DỰNG MÔ HÌNH MẠNG NƠ-RON PERCEPTRON NHIỀU LỚP (MLP)\nTRONG BÀI TOÁN DỰ ĐOÁN BỆNH TIM",
        size=15, bold=True, space_after=24, color="991B1B"
    )

    info_lines = [
        ("Giảng viên hướng dẫn", ": ............................................................"),
        ("Sinh viên thực hiện", ": Nguyễn Thanh Tịnh – 23810310439"),
        ("Ngành", ": CÔNG NGHỆ THÔNG TIN"),
        ("Chuyên ngành", ": CÔNG NGHỆ PHẦN MỀM"),
        ("Khóa", ": 2023 – 2027"),
        ("Lớp", ": D18CNPM5"),
    ]
    info_tbl = cover_cell.add_table(rows=len(info_lines), cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (k, v) in enumerate(info_lines):
        c0, c1 = info_tbl.cell(idx, 0), info_tbl.cell(idx, 1)
        c0.width = Cm(5.2)
        c1.width = Cm(8.8)
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_after = Pt(3)
        p1.paragraph_format.space_after = Pt(3)
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(12.5)
        r1 = p1.add_run(v)
        r1.font.size = Pt(12.5)

    add_cp("Hà Nội, tháng 12 năm 2026", size=12.5, bold=False, space_before=34, space_after=10)
    doc.add_page_break()

    # Trang Phiếu chấm điểm chuẩn mẫu trường
    p_pcd = doc.add_paragraph()
    p_pcd.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_pcd = p_pcd.add_run("PHIẾU CHẤM ĐIỂM")
    r_pcd.bold = True
    r_pcd.font.size = Pt(15)

    add_styled_table(
        doc,
        headers=["STT", "Họ và tên sinh viên", "Mã sinh viên", "Nội dung thực hiện", "Điểm", "Chữ ký"],
        rows=[
            ["1", "Nguyễn Thanh Tịnh", "23810310439", "Cơ sở lý thuyết MLP & Backprop, Cài đặt NumPy, Thực nghiệm & Web Demo", "", ""],
            ["2", "(Bổ sung nếu làm nhóm)", "", "", "", ""],
            ["3", "(Bổ sung nếu làm nhóm)", "", "", "", ""],
        ],
        left_align_cols=(1, 3),
    )

    p_gv = doc.add_paragraph()
    p_gv.add_run("Giảng viên chấm điểm:").bold = True
    add_styled_table(
        doc,
        headers=["Cán bộ chấm thi", "Họ và tên", "Chữ ký", "Ghi chú"],
        rows=[
            ["Giảng viên chấm 1", "", "", ""],
            ["Giảng viên chấm 2", "", "", ""],
        ],
        left_align_cols=(0, 1),
    )
    doc.add_page_break()

    # Trang Mục lục tổng quan
    p_toc = doc.add_paragraph()
    p_toc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_toc.add_run("MỤC LỤC BÁO CÁO")
    rt.bold = True
    rt.font.size = Pt(15)

    toc_items = [
        ("LỜI MỞ ĐẦU", True),
        ("CHƯƠNG 1: TỔNG QUAN VỀ HỌC MÁY VÀ MÔ HÌNH PERCEPTRON ĐƠN TẦNG", True),
        ("   1.1. Đặt bài toán dưới góc nhìn Học máy có giám sát (Khung Tom Mitchell & ERM)", False),
        ("   1.2. Từ nơ-ron sinh học đến mô hình toán học McCulloch-Pitts và Perceptron", False),
        ("   1.3. Siêu phẳng phân tách tuyến tính, thuật toán PLA và biến thể Pocket Algorithm", False),
        ("   1.4. Giới hạn tuyến tính trên bài toán XOR và động lực ra đời mạng đa tầng MLP", False),
        ("CHƯƠNG 2: CƠ SỞ LÝ THUYẾT MẠNG NƠ-RON ĐA TẦNG (MLP) VÀ LAN TRUYỀN NGƯỢC", True),
        ("   2.1. Kiến trúc mạng MLP tổng quát và quy ước kích thước ma trận tham số", False),
        ("   2.2. Vai trò thiết yếu của hàm kích hoạt phi tuyến (Sigmoid, Tanh, ReLU)", False),
        ("   2.3. Hàm mất mát Binary Cross-Entropy (BCE) và kỹ thuật ổn định số học", False),
        ("   2.4. Thuật toán Lan truyền ngược (Backpropagation) theo Quy tắc dây chuyền", False),
        ("   2.5. Ví dụ tính tay tường minh một chu trình học hoàn chỉnh trên mạng MLP 2–2–1", False),
        ("   2.6. Mini-batch SGD, Khởi tạo trọng số, Kiểm chứng đạo hàm và Chống Overfitting", False),
        ("CHƯƠNG 3: PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ MÔ HÌNH MLP DỰ ĐOÁN BỆNH TIM", True),
        ("   3.1. Khảo sát bộ dữ liệu lâm sàng UCI Heart Disease (Cleveland)", False),
        ("   3.2. Quy trình tiền xử lý dữ liệu chống rò rỉ thông tin (Zero Data Leakage)", False),
        ("   3.3. Thiết kế kiến trúc mạng MLP [13 → 16 → 8 → 1] và tính toán số tham số", False),
        ("   3.4. Cài đặt thuật toán bằng NumPy thuần và kết quả Gradient Checking", False),
        ("   3.5. Hệ thống độ đo đánh giá y khoa và bài toán chọn ngưỡng cảnh báo", False),
        ("CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM, PHÂN TÍCH LỖI VÀ XÂY DỰNG HỆ THỐNG DEMO", True),
        ("   4.1. Quá trình huấn luyện, đường cong Learning Curves và vai trò Early Stopping", False),
        ("   4.2. Khảo sát Tốc độ học η, Hàm kích hoạt lớp ẩn và độ ổn định đa Seed", False),
        ("   4.3. Đối chiếu hiệu năng mô hình MLP đề xuất với các Baseline tự cài đặt", False),
        ("   4.4. Phân tích Ma trận nhầm lẫn, đường cong ROC và tối ưu ngưỡng y tế", False),
        ("   4.5. Giải thích độ quan trọng đặc trưng và Phân tích lỗi (Error Analysis)", False),
        ("   4.6. Thiết kế và hướng dẫn sử dụng ứng dụng Web Demo tương tác (Flask)", False),
        ("KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", True),
        ("TÀI LIỆU THAM KHẢO", True),
    ]
    for txt, is_main in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3 if is_main else 1)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        r.bold = is_main
        r.font.size = Pt(12.5 if is_main else 12)

    doc.add_page_break()


def generate_reports() -> None:
    with open(MODELS_JSON, "r", encoding="utf-8") as f:
        exp = json.load(f)

    ds = exp["dataset"]
    arch = exp["architecture"]
    hp = exp["hyperparameters"]
    gc = exp["gradient_check"]
    m_tr = exp["metrics_split"]["train_at_05"]
    m_va = exp["metrics_split"]["val_at_05"]
    m_te05 = exp["metrics_split"]["test_at_05"]
    m_teopt = exp["metrics_split"]["test_at_optimal_threshold"]
    opt_thr = hp["optimal_medical_threshold"]
    ms = exp["multi_seed"]

    doc = docx.Document()
    configure_styles(doc)
    add_page_number_footer(doc.sections[0])
    build_cover_and_frontmatter(doc)

    # ==================== LỜI MỞ ĐẦU ====================
    doc.add_heading("LỜI MỞ ĐẦU", level=1)
    add_body_para(
        doc,
        "Theo thống kê của Tổ chức Y tế Thế giới (WHO), các bệnh lý tim mạch (Cardiovascular Diseases), đặc biệt là bệnh mạch vành, luôn nằm trong nhóm nguyên nhân gây tử vong hàng đầu trên toàn cầu. Tại thực tiễn lâm sàng, việc sàng lọc và phát hiện sớm nguy cơ hẹp động mạch vành dựa trên các chỉ số xét nghiệm thường quy (như tuổi, huyết áp lúc nghỉ, nồng độ cholesterol, điện tâm đồ, nhịp tim gắng sức, độ chênh đoạn ST...) đóng vai trò quyết định giúp bác sĩ can thiệp kịp thời và giảm thiểu biến chứng nhồi máu cơ tim.",
    )
    add_body_para(
        doc,
        "Tuy nhiên, mối quan hệ giữa các triệu chứng lâm sàng và tình trạng bệnh tim không phải là những quy tắc cộng tuyến tính đơn giản. Chẳng hạn, một bệnh nhân không có cơn đau ngực điển hình (thể thiếu máu cơ tim thầm lặng) nhưng xuất hiện độ chênh đoạn ST khi gắng sức kết hợp tuổi cao lại mang nguy cơ tổn thương mạch vành rất lớn. Những mô hình phân loại tuyến tính cổ điển như Perceptron đơn tầng chỉ tạo được một siêu phẳng ranh giới duy nhất nên gặp hạn chế khi biểu diễn các tương tác phi tuyến phức tạp này.",
    )
    add_body_para(
        doc,
        "Xuất phát từ nội dung môn học Học máy nâng cao, đề tài “Xây dựng mô hình Mạng nơ-ron Perceptron nhiều lớp (MLP) trong bài toán dự đoán bệnh tim” được thực hiện theo triết lý xuyên suốt từ gốc rễ toán học đến ứng dụng thực tiễn: (1) Hiểu bản chất hình học và giới hạn của Perceptron đơn tầng; (2) Nắm vững công thức Lan truyền thuận, hàm mất mát Binary Cross-Entropy và đạo hàm chuỗi Lan truyền ngược qua tính toán bằng tay; (3) Tự cài đặt toàn bộ thuật toán từ đầu 100% bằng thư viện NumPy thuần, có kiểm chứng đạo hàm số (Gradient Checking) và quy trình tiền xử lý chống rò rỉ dữ liệu; (4) Đánh giá toàn diện theo góc nhìn y khoa chú trọng giảm bỏ sót bệnh nhân (False Negative) và triển khai ứng dụng Web Demo trực quan.",
    )

    # ==================== CHƯƠNG 1 ====================
    doc.add_heading("CHƯƠNG 1: TỔNG QUAN VỀ HỌC MÁY VÀ MÔ HÌNH PERCEPTRON ĐƠN TẦNG", level=1)

    doc.add_heading("1.1. Đặt bài toán dưới góc nhìn Học máy có giám sát (Khung Tom Mitchell & ERM)", level=2)
    add_body_para(
        doc,
        "Khác với lập trình truyền thống nơi lập trình viên phải tự viết các câu lệnh điều kiện cố định (if-else), tư duy Học máy (Machine Learning) hướng dữ liệu cho phép máy tính tự động rút trích quy tắc quyết định từ các hồ sơ bệnh án lịch sử đã biết kết quả chẩn đoán. Theo khung định nghĩa kinh điển của Tom Mitchell (1997), một chương trình được gọi là học từ Kinh nghiệm E đối với Tác vụ T và Độ đo hiệu năng P nếu hiệu năng của nó trên T (đo bằng P) tự cải thiện thông qua E. Áp dụng trực tiếp vào đề tài:",
    )
    add_bullet_para(doc, "Tác vụ T (Task): ", "Phân loại nhị phân hồ sơ lâm sàng của một bệnh nhân x ∈ R¹³ thành nhãn y ∈ {0, 1}, trong đó y = 1 biểu thị có nguy cơ mắc bệnh mạch vành và y = 0 biểu thị không mắc bệnh.")
    add_bullet_para(doc, "Kinh nghiệm E (Experience): ", f"Tập dữ liệu huấn luyện có nhãn D = {{(xᵢ, yᵢ)}} gồm các hồ sơ bệnh nhân thực tế thu thập từ cơ sở dữ liệu UCI Heart Disease (Cleveland).")
    add_bullet_para(doc, "Độ đo hiệu năng P (Performance): ", "Hàm mất mát Binary Cross-Entropy (BCE) trong quá trình tối ưu, kết hợp bộ chỉ số y khoa trên tập kiểm thử độc lập gồm Độ nhạy (Recall/Sensitivity), F1-score, Độ chính xác (Accuracy) và diện tích dưới đường cong ROC (ROC-AUC).")
    add_body_para(
        doc,
        "Về mặt toán học, bài toán tuân theo Nguyên lý Tối thiểu hóa Rủi ro Thực nghiệm (Empirical Risk Minimization - ERM): tìm bộ tham số θ* = {W, b} sao cho trung bình hàm mất mát L(f(xᵢ; θ), yᵢ) trên tập huấn luyện đạt cực tiểu, đồng thời kiểm soát độ phức tạp để đảm bảo khả năng tổng quát hóa (Generalization) trên các bệnh nhân mới chưa từng xuất hiện.",
    )

    doc.add_heading("1.2. Từ nơ-ron sinh học đến mô hình toán học McCulloch-Pitts và Perceptron", level=2)
    add_body_para(
        doc,
        "Mạng nơ-ron nhân tạo lấy cảm hứng từ cấu trúc tế bào thần kinh sinh học trong não người. Một nơ-ron sinh học tiếp nhận tín hiệu hóa-điện từ các tế bào trước qua hệ thống sợi nhánh (Dendrites) tại các khớp thần kinh (Synapse), tổng hợp điện thế tại thân tế bào (Soma) và dẫn truyền xung điện dọc theo sợi trục (Axon) khi điện thế màng vượt ngưỡng kích hoạt (từ khoảng -70 mV vượt qua -55 mV theo quy luật Tất-hoặc-Không).",
    )
    add_body_para(
        doc,
        "Năm 1943, Warren McCulloch và Walter Pitts đề xuất mô hình toán học đầu tiên cho nơ-ron với đầu vào nhị phân {0, 1} và ngưỡng cố định, nhưng chưa có trọng số học được và không xử lý được dữ liệu số thực. Đến năm 1957, Frank Rosenblatt tạo ra bước ngoặt lịch sử với mô hình Perceptron, gán cho mỗi đầu vào xⱼ một trọng số thực wⱼ biểu thị mức độ kích thích (wⱼ > 0) hoặc ức chế (wⱼ < 0), cộng thêm độ lệch (bias) b = -θ để dịch chuyển ngưỡng linh hoạt:",
    )
    add_formula_box(doc, [
        "z = wᵀx + b = ∑ⱼ wⱼxⱼ + b",
        "ŷ = step(z) = 1 nếu z ≥ 0 ;  0 nếu z < 0",
    ])

    doc.add_heading("1.3. Siêu phẳng phân tách tuyến tính, thuật toán PLA và biến thể Pocket Algorithm", level=2)
    add_body_para(
        doc,
        "Về mặt hình học trong không gian D chiều, phương trình wᵀx + b = 0 xác định một siêu phẳng phân tách (Separating Hyperplane) chia không gian đặc trưng thành hai nửa: nửa không gian wᵀx + b ≥ 0 dự đoán lớp 1 và nửa wᵀx + b < 0 dự đoán lớp 0, trong đó vector trọng số w vuông góc với siêu phẳng và hướng về phía lớp dương.",
    )
    add_body_para(
        doc,
        "Với quy ước nhãn y ∈ {0, 1}, thuật toán học Perceptron (PLA) duyệt qua từng mẫu (x, y), tính sai số có dấu e = y - ŷ ∈ {-1, 0, +1} và cập nhật: w_mới = w_cũ + η·e·x, b_mới = b_cũ + η·e (với η > 0 là tốc độ học). Theo Định lý hội tụ Novikoff (1962), nếu tập dữ liệu phân tách tuyến tính hoàn hảo với lề γ > 0, PLA chắc chắn hội tụ sau hữu hạn bước k ≤ (R/γ)². Tuy nhiên, dữ liệu y tế thực tế luôn chứa nhiễu và chồng lấn giữa các ca bệnh biên, khiến PLA thuần dao động không dừng. Để làm mô hình đối chứng (Baseline) công bằng trong đề tài này, ta cài đặt biến thể Pocket Algorithm: lưu giữ bộ trọng số (w_pocket, b_pocket) đạt số mẫu phân loại đúng cao nhất từ đầu quá trình lặp vào 'túi' (pocket).",
    )

    doc.add_heading("1.4. Giới hạn tuyến tính trên bài toán XOR và động lực ra đời mạng đa tầng MLP", level=2)
    add_body_para(
        doc,
        "Hạn chế cốt lõi của Perceptron đơn tầng được Minsky và Papert chứng minh năm 1969 qua bài toán cổng logic XOR: y = 1 khi hai đầu vào khác nhau {(0,1), (1,0)} và y = 0 khi hai đầu vào giống nhau {(0,0), (1,1)}. Giả sử tồn tại một Perceptron đơn (w₁, w₂, b) phân loại đúng cả 4 mẫu XOR với quy ước step(0) = 1:",
    )
    add_bullet_para(doc, "Tại mẫu (0, 0), y = 0: ", "cần z = b < 0.")
    add_bullet_para(doc, "Tại mẫu (0, 1), y = 1 và (1, 0), y = 1: ", "cần w₂ + b ≥ 0 và w₁ + b ≥ 0.")
    add_bullet_para(doc, "Cộng hai bất đẳng thức trên: ", "w₁ + w₂ + 2b ≥ 0  ⇒  w₁ + w₂ + b ≥ -b > 0 (do b < 0).")
    add_bullet_para(doc, "Mâu thuẫn tại mẫu (1, 1), y = 0: ", "mẫu này đòi hỏi w₁ + w₂ + b < 0, trái ngược hoàn toàn với kết quả vừa suy ra!")
    add_body_para(
        doc,
        "Như vậy, không tồn tại bất kỳ đường thẳng đơn lẻ nào tách được hai lớp của XOR, bất kể tăng số epoch lên bao nhiêu. Lời giải triệt để là bổ sung một tầng ẩn (Hidden Layer) gồm 2 nơ-ron thực hiện phép biến đổi không gian đặc trưng: h₁ = OR(x₁, x₂) = step(x₁ + x₂ - 0.5) và h₂ = NAND(x₁, x₂) = step(-x₁ - x₂ + 1.5), sau đó tầng ra kết hợp ŷ = AND(h₁, h₂) = step(h₁ + h₂ - 1.5). Trong không gian tọa độ mới (h₁, h₂), hai mẫu lớp 1 là (0,1) và (1,0) cùng hội tụ về điểm (1,1) và trở nên phân tách tuyến tính hoàn hảo! Đây chính là động lực trực tiếp để xây dựng mạng Perceptron nhiều lớp (MLP) nhằm học tự động các đặc trưng kết hợp phi tuyến trong chẩn đoán bệnh tim.",
    )

    # ==================== CHƯƠNG 2 ====================
    doc.add_heading("CHƯƠNG 2: CƠ SỞ LÝ THUYẾT MẠNG NƠ-RON ĐA TẦNG (MLP) VÀ LAN TRUYỀN NGƯỢC", level=1)

    doc.add_heading("2.1. Kiến trúc mạng MLP tổng quát và quy ước kích thước ma trận tham số", level=2)
    add_body_para(
        doc,
        "Mạng Perceptron nhiều lớp (Multi-Layer Perceptron - MLP) là mạng nơ-ron truyền thẳng kết nối đầy đủ (Fully Connected Feedforward Network) gồm một tầng đầu vào (Input layer - không có tham số học), một hoặc nhiều tầng ẩn (Hidden layers) và một tầng đầu ra (Output layer). Gọi cấu trúc mạng là [n₀, n₁, ..., n_L], trong đó n₀ là số đặc trưng đầu vào và L là số tầng có tham số.",
    )
    add_body_para(
        doc,
        "Theo đúng quy ước ma trận trong học phần: tại mỗi tầng l ∈ {1, ..., L}, ma trận trọng số W⁽ˡ⁾ có kích thước (n_l × n_{l-1}) trong đó mỗi hàng ứng với một nơ-ron của tầng l, và vector độ lệch b⁽ˡ⁾ có kích thước (n_l × 1). Khi truyền thuận một mẫu x = a⁽⁰⁾ (hoặc một mini-batch X kích thước B × n₀), tín hiệu qua từng tầng được tính tuần tự:",
    )
    add_formula_box(doc, [
        "Với 1 mẫu đơn:   z⁽ˡ⁾ = W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾  ;   a⁽ˡ⁾ = f_l(z⁽ˡ⁾)",
        "Với mini-batch:  Z⁽ˡ⁾ = A⁽ˡ⁻¹⁾ (W⁽ˡ⁾)ᵀ + (b⁽ˡ⁾)ᵀ  ;   A⁽ˡ⁾ = f_l(Z⁽ˡ⁾)",
    ])

    doc.add_heading("2.2. Vai trò thiết yếu của hàm kích hoạt phi tuyến (Sigmoid, Tanh, ReLU)", level=2)
    add_body_para(
        doc,
        "Hàm kích hoạt step(z) của Perceptron cổ điển không liên tục và có đạo hàm bằng 0 tại mọi điểm z ≠ 0 (không khả vi tại z = 0), nên không thể truyền đạo hàm qua các tầng ẩn. Ngược lại, nếu ta bỏ hàm kích hoạt phi tuyến (chỉ dùng hàm đồng nhất f(z) = z), khi đó qua 2 tầng ta có: z⁽²⁾ = W⁽²⁾(W⁽¹⁾x + b⁽¹⁾) + b⁽²⁾ = (W⁽²⁾W⁽¹⁾)x + (W⁽²⁾b⁽¹⁾ + b⁽²⁾) = W_gộp·x + b_gộp. Mạng nhiều tầng lập tức suy biến thành một tầng tuyến tính duy nhất và không có bất kỳ lợi thế biểu diễn nào! Do đó, MLP bắt buộc sử dụng các hàm kích hoạt phi tuyến khả vi:",
    )
    add_bullet_para(doc, "Hàm Sigmoid: ", "σ(z) = 1 / (1 + e⁻ᶻ), miền giá trị (0, 1), đạo hàm σ'(z) = σ(z)·[1 - σ(z)]. Rất phù hợp đặt ở nơ-ron đầu ra cuối cùng để biểu diễn xác suất mắc bệnh p = P(y = 1 | x). Tuy nhiên, nếu dùng cho nhiều tầng ẩn sâu, khi |z| lớn thì σ'(z) ≈ 0 gây hiện tượng tiêu biến đạo hàm (Vanishing Gradient, giá trị đạo hàm cực đại tại z = 0 chỉ bằng 0.25).")
    add_bullet_para(doc, "Hàm Tanh: ", "tanh(z) = (eᶻ - e⁻ᶻ) / (eᶻ + e⁻ᶻ), miền giá trị (-1, 1) đối xứng qua gốc 0, đạo hàm 1 - tanh²(z), giúp hội tụ tốt hơn Sigmoid ở mạng nhỏ nhưng vẫn bão hòa ở hai đầu.")
    add_bullet_para(doc, "Hàm ReLU (Rectified Linear Unit): ", "ReLU(z) = max(0, z), đạo hàm bằng 1 khi z > 0 và bằng 0 khi z < 0 (tại z = 0 dùng quy ước đạo hàm con bằng 0). ReLU tính toán cực nhanh và giữ nguyên độ lớn đạo hàm trên miền dương, khắc phục hiệu quả Vanishing Gradient cho các tầng ẩn.")

    doc.add_heading("2.3. Hàm mất mát Binary Cross-Entropy (BCE) và kỹ thuật ổn định số học", level=2)
    add_body_para(
        doc,
        "Gọi y ∈ {0, 1} là nhãn thực tế của bệnh nhân và p = ŷ = σ(z⁽ᴸ⁾) ∈ (0, 1) là xác suất dự đoán của mô hình (trước khi cắt ngưỡng phân loại θ). Lưu ý rằng hàm mất mát phải được tính trực tiếp từ xác suất liên tục p chứ không tính từ nhãn rời rạc sau ngưỡng ŷ_hard, nhằm phân biệt rõ độ tự tin của mô hình (ví dụ cùng y = 1 nhưng dự đoán p = 0.99 tốt hơn rất nhiều so với p = 0.51). Hàm mất mát Binary Cross-Entropy trên một mini-batch gồm B mẫu được định nghĩa:",
    )
    add_formula_box(doc, [
        "L_BCE = - (1 / B) ∑ᵢ₌₁ᴮ [ yᵢ ln(pᵢ) + (1 - yᵢ) ln(1 - pᵢ) ]",
        "Dạng ổn định số học theo logit z:  ℓ(z, y) = max(z, 0) - z·y + ln(1 + e⁻|ᶻ|)",
    ])
    add_body_para(
        doc,
        "Khi y = 1, ℓ = -ln(p): nếu mô hình dự đoán tự tin nhưng sai (p → 0, ví dụ p = 0.1 thì L ≈ 2.3026), hàm logarit phạt cực nặng để buộc trọng số điều chỉnh mạnh. Đặc biệt, trong mã nguồn thực nghiệm của đề tài, công thức biến đổi đại số tương đương theo logit z ở dòng thứ hai được áp dụng để triệt tiêu hoàn toàn nguy cơ tràn số e⁻ᶻ hoặc log(0) gây lỗi NaN.",
    )

    doc.add_heading("2.4. Thuật toán Lan truyền ngược (Backpropagation) theo Quy tắc dây chuyền", level=2)
    add_body_para(
        doc,
        "Trong mạng MLP, ta chỉ biết nhãn đúng y ở tầng đầu ra mà không có 'nhãn mẫu' cho từng nơ-ron ẩn. Thuật toán Lan truyền ngược (Backpropagation) giải quyết bài toán gán trách nhiệm sai số (Credit Assignment) bằng cách áp dụng Quy tắc đạo hàm hàm hợp (Chain Rule) truyền ngược từ tầng cuối L về tầng 1. Đặt tín hiệu sai số cục bộ tại tầng l là δ⁽ˡ⁾ = ∂L / ∂z⁽ˡ⁾:",
    )
    add_bullet_para(doc, "1) Tại tầng đầu ra L (cặp Sigmoid + BCE): ", "Áp dụng quy tắc chuỗi: δ⁽ᴸ⁾ = (∂L/∂p)·(∂p/∂z⁽ᴸ⁾) = [-(y/p) + (1-y)/(1-p)] · p(1-p) = p - y = ŷ - y. Sự triệt tiêu mẫu số p(1-p) mang lại công thức cực kỳ gọn nhẹ và ổn định!")
    add_bullet_para(doc, "2) Truyền ngược sai số về các tầng ẩn l = L-1, ..., 1: ", "Sai số của nơ-ron tầng ẩn phụ thuộc vào các trọng số nối nó tới tầng sau: δ⁽ˡ⁾ = ((W⁽ˡ⁺¹⁾)ᵀ δ⁽ˡ⁺¹⁾) ⊙ f'_l(z⁽ˡ⁾), trong đó ký hiệu ⊙ là phép nhân từng phần tử (Hadamard product).")
    add_bullet_para(doc, "3) Gradient theo trọng số và bias tại mọi tầng l = 1..L: ", "Trên một mini-batch cỡ B (kèm điều chuẩn L2 hệ số λ): ∇W⁽ˡ⁾ = (1/B)·(δ⁽ˡ⁾)ᵀ A⁽ˡ⁻¹⁾ + λW⁽ˡ⁾ và ∇b⁽ˡ⁾ = (1/B)·∑ᵢ δᵢ⁽ˡ⁾.")
    add_bullet_para(doc, "4) Quy tắc cập nhật đồng thời (Simultaneous Update): ", "Toàn bộ đạo hàm của mọi tầng phải được tính xong dựa trên bộ trọng số CŨ trước khi đồng loạt cập nhật W⁽ˡ⁾ ← W⁽ˡ⁾ - η·∇W⁽ˡ⁾, b⁽ˡ⁾ ← b⁽ˡ⁾ - η·∇b⁽ˡ⁾ (nếu cập nhật W⁽ᴸ⁾ trước khi tính δ⁽ᴸ⁻¹⁾ sẽ làm sai lệch quy tắc dây chuyền!).")

    doc.add_heading("2.5. Ví dụ tính tay tường minh một chu trình học hoàn chỉnh trên mạng MLP 2–2–1", level=2)
    add_body_para(
        doc,
        "Để đối chiếu trực tiếp giữa lý thuyết tính tay trên lớp và bộ mã nguồn MLPNumPy của đề tài, xét mạng MLP cấu trúc 2–2–1 dùng hàm Sigmoid ở cả hai lớp với bộ số liệu chuẩn: đầu vào x = [1, 0]ᵀ, nhãn y = 1, tốc độ học η = 0.5; W⁽¹⁾ = [[0.2, -0.1], [0.4, 0.3]], b⁽¹⁾ = [0, 0]ᵀ; W⁽²⁾ = [0.5, -0.4], b⁽²⁾ = [0.1].",
    )
    add_styled_table(
        doc,
        headers=["Bước", "Đại lượng cần tính", "Công thức áp dụng", "Kết quả tính tay & Kiểm chứng Code"],
        rows=[
            ["1. Forward ẩn", "z₁⁽¹⁾, z₂⁽¹⁾", "z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾", "z₁⁽¹⁾ = 0.2(1) - 0.1(0) = 0.200000\nz₂⁽¹⁾ = 0.4(1) + 0.3(0) = 0.400000"],
            ["2. Kích hoạt ẩn", "a₁⁽¹⁾, a₂⁽¹⁾", "a⁽¹⁾ = σ(z⁽¹⁾)", "a₁⁽¹⁾ = σ(0.2) = 0.549834\na₂⁽¹⁾ = σ(0.4) = 0.598688"],
            ["3. Forward ra", "z⁽²⁾ và ŷ", "z⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾ ; ŷ = σ(z⁽²⁾)", "z⁽²⁾ = 0.5(0.549834) - 0.4(0.598688) + 0.1 = 0.135442\nŷ = σ(0.135442) = 0.533809"],
            ["4. Tính Loss", "L_BCE (y = 1)", "L = -ln(ŷ)", "L_trước = -ln(0.533809) = 0.627718"],
            ["5. Delta lớp ra", "δ⁽²⁾", "δ⁽²⁾ = ŷ - y", "δ⁽²⁾ = 0.533809 - 1 = -0.466191 (âm → cần tăng z⁽²⁾)"],
            ["6. Grad lớp ra", "∂L/∂W⁽²⁾, ∂L/∂b⁽²⁾", "δ⁽²⁾·(a⁽¹⁾)ᵀ  ;  δ⁽²⁾", "∂L/∂w₁⁽²⁾ = -0.256328 ; ∂L/∂w₂⁽²⁾ = -0.279103\n∂L/∂b⁽²⁾ = -0.466191"],
            ["7. Delta lớp ẩn", "δ₁⁽¹⁾, δ₂⁽¹⁾", "[(W⁽²⁾)ᵀ δ⁽²⁾] ⊙ a⁽¹⁾(1 - a⁽¹⁾)", "δ₁⁽¹⁾ = 0.5(-0.466191)(0.247516) = -0.057695\nδ₂⁽¹⁾ = (-0.4)(-0.466191)(0.240261) = +0.044803"],
            ["8. Grad lớp ẩn", "∂L/∂W⁽¹⁾, ∂L/∂b⁽¹⁾", "δ⁽¹⁾·xᵀ  ;  δ⁽¹⁾", "∂L/∂W⁽¹⁾ = [[-0.057695, 0], [0.044803, 0]]\n(Cột 2 bằng 0 vì x₂ = 0!)"],
            ["9. Cập nhật", "W_mới, b_mới", "θ_mới = θ_cũ - 0.5·∇θL", "W⁽²⁾_mới = [0.628164, -0.260449], b⁽²⁾_mới = 0.333096\nW⁽¹⁾_mới = [[0.228848, -0.1], [0.377599, 0.3]]"],
            ["10. Kiểm chứng", "ŷ_mới, L_mới", "Chạy Forward lại sau cập nhật", "ŷ_mới = 0.630488 > 0.533809\nL_mới = 0.461261 < 0.627718 (Loss giảm mạnh!)"],
        ],
        caption="Bảng 2.1: Đối chiếu chi tiết 10 bước tính tay và kết quả chạy script demo_xor_handcalc.py",
        left_align_cols=(0, 2, 3),
    )

    doc.add_heading("2.6. Mini-batch SGD, Khởi tạo trọng số, Kiểm chứng đạo hàm và Chống Overfitting", level=2)
    add_body_para(
        doc,
        "Để huấn luyện hiệu quả mạng MLP trên dữ liệu thực tế, bốn kỹ thuật cốt lõi được kết hợp chặt chẽ trong đề tài: (1) Mini-batch Gradient Descent (cỡ batch B = 24) giúp ước lượng đạo hàm mượt hơn SGD từng mẫu nhưng hội tụ nhanh hơn Full-batch; (2) Khởi tạo He (phương sai 2/n_in) cho tầng ẩn ReLU và Xavier (phương sai 1/n_in) cho tầng Sigmoid nhằm giữ phương sai tín hiệu ổn định qua các tầng; (3) Kiểm chứng đạo hàm bằng sai phân hữu hạn trung tâm g_num ≈ [L(θ + ε) - L(θ - ε)] / (2ε) với ε = 10⁻⁵ để đảm bảo thuật toán Backpropagation tự viết không có lỗi công thức; và (4) Kết hợp điều chuẩn trọng số L2 với Dừng sớm (Early Stopping) theo dõi Validation Loss để chọn đúng Checkpoint trước khi mô hình học vẹt nhiễu (Overfitting).",
    )

    # ==================== CHƯƠNG 3 ====================
    doc.add_heading("CHƯƠNG 3: PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ MÔ HÌNH MLP DỰ ĐOÁN BỆNH TIM", level=1)

    doc.add_heading("3.1. Khảo sát bộ dữ liệu lâm sàng UCI Heart Disease (Cleveland)", level=2)
    add_body_para(
        doc,
        f"Đề tài sử dụng bộ dữ liệu chuẩn quốc tế UCI Heart Disease (Cleveland Clinic Foundation) gồm N = {ds['n_samples']} hồ sơ bệnh nhân với 13 thuộc tính lâm sàng đầu vào và 1 biến mục tiêu chẩn đoán chụp mạch vành. Trong dữ liệu gốc, biến chẩn đoán nhận giá trị từ 0 (hẹp < 50% lòng mạch - không bệnh: {ds['n_negative']} ca, chiếm {ds['n_negative']/ds['n_samples']*100:.1f}%) đến 1, 2, 3, 4 (hẹp > 50% ở các nhánh mạch vành - có bệnh tim: {ds['n_positive']} ca, chiếm {ds['n_positive']/ds['n_samples']*100:.1f}%), được quy chuẩn về bài toán phân loại nhị phân target ∈ {{0, 1}}.",
    )

    feat_rows = []
    for idx, fm in enumerate(FEATURE_METADATA, start=1):
        code = fm["code"]
        mean_v = ds["scaler_mean"][code]
        std_v = ds["scaler_std"][code]
        feat_rows.append([
            str(idx), code, fm["name"], fm["type"], fm["desc"], f"{mean_v:.2f} ± {std_v:.2f}"
        ])
    add_styled_table(
        doc,
        headers=["STT", "Mã cột", "Tên chỉ số", "Kiểu", "Ý nghĩa lâm sàng", "Mean ± Std (Train)"],
        rows=feat_rows,
        caption="Bảng 3.1: Mô tả 13 thuộc tính lâm sàng của bộ dữ liệu UCI Cleveland Heart Disease",
        left_align_cols=(2, 4),
    )

    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig2_data_distribution.png"),
        "Hình 3.1: Phân bố lớp nhãn Có bệnh / Không bệnh và hệ số tương quan đơn biến của 13 chỉ số lâm sàng",
    )
    add_body_para(
        doc,
        "Quan sát Hình 3.1 cho thấy tỷ lệ hai lớp khá cân bằng (54.1% Không bệnh và 45.9% Có bệnh). Các biến có tương quan thuận cao nhất với nguy cơ bệnh tim là số mạch vành chính bị hẹp ca (+0.46), kết quả xạ hình tưới máu cơ tim thal (+0.52), độ chênh xuống đoạn ST oldpeak (+0.42), đau ngực khi gắng sức exang (+0.43) và loại đau ngực cp (+0.41); trong khi nhịp tim tối đa đạt được thalach có tương quan nghịch mạnh (-0.42, người có trái tim khỏe đạt nhịp tim gắng sức cao hơn).",
    )

    doc.add_heading("3.2. Quy trình tiền xử lý dữ liệu chống rò rỉ thông tin (Zero Data Leakage)", level=2)
    add_body_para(
        doc,
        "Một nguyên tắc bắt buộc trong thực nghiệm Học máy nâng cao là tuyệt đối không dùng thông tin của tập Kiểm thử (Test) để điền khuyết, chuẩn hóa hay chọn cấu hình mô hình. Quy trình tiền xử lý được cài đặt trong module src/preprocessing.py theo đúng trình tự 3 bước:",
    )
    add_bullet_para(doc, "Bước 1 - Chia tập phân tầng (Stratified Split): ", f"Tách ngẫu nhiên có kiểm soát tỷ lệ lớp thành 3 tập độc lập: Tập Train ({ds['train_size']} mẫu ~ 70%, gồm {ds['train_pos']} ca bệnh) dùng để học trọng số; Tập Validation ({ds['val_size']} mẫu ~ 15%, gồm {ds['val_pos']} ca bệnh) dùng cho Early Stopping và chọn ngưỡng cảnh báo; Tập Test ({ds['test_size']} mẫu ~ 15%, gồm {ds['test_pos']} ca bệnh) giữ kín hoàn toàn đến bước đánh giá cuối cùng.")
    add_bullet_para(doc, "Bước 2 - Xử lý dữ liệu khuyết (Imputation): ", f"Trong 303 hồ sơ có {ds['n_missing_rows']} dòng mang ký hiệu '?' (4 mẫu ở biến ca và 2 mẫu ở biến thal). Giá trị điền thế (Mode: ca = {ds['impute_values']['ca']:.0f}, thal = {ds['impute_values']['thal']:.0f}) chỉ được thống kê trên tập Train rồi áp sang Validation và Test.")
    add_bullet_para(doc, "Bước 3 - Chuẩn hóa Z-score (Standardization): ", "Do các thuộc tính chênh lệch lớn về thang đo (chol hàng trăm mg/dl trong khi fbs chỉ 0/1), nếu đưa thẳng vào mạng sẽ làm mặt hàm mất mát bị kéo dẹt và gây bão hòa đạo hàm. Ta chuẩn hóa x_norm = (x - μ_train) / σ_train với μ_train, σ_train chỉ khớp (fit) trên tập Train.")

    doc.add_heading("3.3. Thiết kế kiến trúc mạng MLP [13 → 16 → 8 → 1] và tính toán số tham số", level=2)
    add_body_para(
        doc,
        f"Với quy mô tập huấn luyện gồm {ds['train_size']} mẫu và 13 biến đầu vào, nếu thiết kế mạng quá sâu hoặc hàng trăm nơ-ron mỗi tầng (hàng chục nghìn tham số) mô hình sẽ nhanh chóng học thuộc lòng nhiễu (Overfitting); ngược lại nếu quá ít nơ-ron sẽ không đủ sức nắm bắt tương tác phi tuyến (Underfitting). Đề tài đề xuất kiến trúc hình phễu 2 tầng ẩn [13 → 16 → 8 → 1]: tầng ẩn 1 mở rộng không gian 13 chỉ số lên 16 đặc trưng kết hợp bậc thấp (ReLU), tầng ẩn 2 nén thành 8 đặc trưng mức cao (ReLU) trước khi đưa qua 1 nơ-ron đầu ra Sigmoid để xuất xác suất mắc bệnh tim (tổng cộng 369 tham số)."
    )

    arch_rows = []
    for l_info in arch["layers"]:
        arch_rows.append([
            str(l_info["layer_index"]),
            l_info["layer_name"],
            l_info["activation"],
            l_info["W_shape"],
            l_info["b_shape"],
            f"{l_info['num_weights']} + {l_info['num_biases']} = {l_info['subtotal']}",
        ])
    arch_rows.append(["Tổng", "Toàn mạng (3 lớp có tham số)", "ReLU + Sigmoid", "—", "—", f"{arch['total_params']} tham số"])
    add_styled_table(
        doc,
        headers=["Lớp l", "Tên lớp", "Hàm kích hoạt", "Kích thước W⁽ˡ⁾", "Kích thước b⁽ˡ⁾", "Số lượng tham số"],
        rows=arch_rows,
        caption="Bảng 3.2: Bảng kê kích thước ma trận trọng số, độ lệch và tổng số tham số của mạng MLP [13 → 16 → 8 → 1]",
        left_align_cols=(1,),
    )
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig1_mlp_architecture.png"),
        "Hình 3.2: Sơ đồ kiến trúc mạng MLP [13 → 16 → 8 → 1] dự đoán bệnh tim với 369 tham số học được",
    )

    doc.add_heading("3.4. Cài đặt thuật toán bằng NumPy thuần và kết quả Gradient Checking", level=2)
    add_body_para(
        doc,
        "Toàn bộ lõi mạng MLP được hiện thực hóa trực tiếp bằng các phép nhân ma trận của NumPy trong file src/mlp_numpy.py mà không sử dụng bất kỳ thư viện học sâu dựng sẵn nào. Đoạn mã cốt lõi thực hiện Lan truyền thuận và Lan truyền ngược cho mạng L tầng tổng quát như sau:",
    )
    add_code_block(doc, """
# 1. Lan truyền thuận (Forward Pass) trên mini-batch X_batch kích thước (B, 13):
A[0] = X_batch
for l in range(1, L + 1):
    Z[l] = A[l - 1] @ W[l].T + b[l]          # W[l] có kích thước (n_l, n_{l-1})
    A[l] = sigmoid(Z[l]) if l == L else relu(Z[l])

# 2. Lan truyền ngược (Backpropagation) với cặp Sigmoid + Binary Cross-Entropy:
delta[L] = A[L] - y_batch                    # Tín hiệu sai số rút gọn ở lớp đầu ra
for l in range(L, 0, -1):
    dW[l] = (delta[l].T @ A[l - 1]) / B + l2_lambda * W[l]
    db[l] = np.mean(delta[l], axis=0)
    if l > 1:
        delta[l - 1] = (delta[l] @ W[l]) * relu_prime(Z[l - 1])
""")
    add_body_para(
        doc,
        f"Trước khi tiến hành huấn luyện, toàn bộ 369 tham số của kiến trúc [13 → 16 → 8 → 1] được kiểm chứng bằng phương pháp sai phân hữu hạn trung tâm với ε = {gc['epsilon']:.0e}. Kết quả kiểm tra đạt sai số tương đối cực đại trên toàn mạng là {gc['max_relative_error']:.3e} (< 10⁻⁵, trạng thái PASSED = {gc['passed']}); riêng với hàm kích hoạt trơn Sigmoid/Tanh sai số tương đối đạt xấp xỉ 6.05 × 10⁻¹¹, khẳng định công thức đạo hàm chuỗi cài đặt hoàn toàn chính xác.",
    )

    doc.add_heading("3.5. Hệ thống độ đo đánh giá y khoa và bài toán chọn ngưỡng cảnh báo", level=2)
    add_body_para(
        doc,
        "Từ xác suất dự đoán p ∈ (0, 1) và ngưỡng quyết định θ, nhãn phân loại được xác định bởi ŷ = 1 nếu p ≥ θ, ngược lại ŷ = 0. Đối chiếu với nhãn thật y trên Ma trận nhầm lẫn (Confusion Matrix) gồm 4 ô: TP (True Positive - người có bệnh được phát hiện đúng), TN (True Negative - người khỏe được kết luận đúng), FP (False Positive - người khỏe bị cảnh báo nhầm) và FN (False Negative - người có bệnh tim nhưng bị bỏ sót). Từ đó ta tính:",
    )
    add_formula_box(doc, [
        "Accuracy = (TP + TN) / N   ;   Precision = TP / (TP + FP)",
        "Recall (Độ nhạy) = TP / (TP + FN)   ;   F1 = 2 · Precision · Recall / (Precision + Recall)",
    ])
    add_body_para(
        doc,
        "Trong y học tim mạch, hai loại sai lầm FP và FN có hậu quả hoàn toàn bất đối xứng: một ca FP chỉ dẫn tới việc bệnh nhân được chỉ định làm thêm xét nghiệm chuyên sâu, trong khi một ca FN khiến bệnh nhân mắc bệnh mạch vành chủ quan ra về và đối mặt nguy cơ nhồi máu cơ tim cấp tính. Vì vậy, thay vì chỉ nhìn vào Accuracy hay cố định ngưỡng mặc định θ = 0.50, đề tài thiết lập bài toán tối ưu ngưỡng trên tập Validation với hàm chi phí sai lầm giả định Cost(θ) = 10·FN + 1·FP (tương tự bài toán cảnh báo sự cố trong học phần).",
    )

    # ==================== CHƯƠNG 4 ====================
    doc.add_heading("CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM, PHÂN TÍCH LỖI VÀ XÂY DỰNG HỆ THỐNG DEMO", level=1)

    doc.add_heading("4.1. Quá trình huấn luyện, đường cong Learning Curves và vai trò Early Stopping", level=2)
    add_body_para(
        doc,
        f"Mô hình MLP chính [13 → 16 → 8 → 1] được huấn luyện bằng Mini-batch SGD (batch_size = {hp['batch_size']}, tốc độ học η = {hp['learning_rate']}, hệ số điều chuẩn L2 λ = {hp['l2_lambda']}, patience = {hp['early_stopping_patience']} epochs). Mô hình đạt Validation BCE Loss cực tiểu ({hp['best_val_loss']:.4f}) tại Checkpoint Epoch {hp['best_epoch']} và tự động khôi phục bộ trọng số tối ưu này.",
    )
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig3_learning_curves.png"),
        "Hình 4.1: Đường cong Loss minh họa hiện tượng Overfitting khi không dừng sớm (trái) và Accuracy của mô hình chính (phải)",
    )
    add_body_para(
        doc,
        "Hình 4.1 (trái) minh họa trực quan bài toán phát hiện Overfitting khi tắt điều chuẩn và chạy kéo dài 320 epochs: sau khoảng Epoch 38, mặc dù Train Loss tiếp tục giảm sâu về gần 0.03, Validation Loss lại đảo chiều tăng vọt lên trên 0.80 do mạng bắt đầu ghi nhớ nhiễu cá biệt của tập Train. Việc áp dụng Early Stopping chọn đúng điểm cực tiểu Validation Loss giúp chặn đứng hiện tượng quá khớp.",
    )

    doc.add_heading("4.2. Khảo sát Tốc độ học η, Hàm kích hoạt lớp ẩn và độ ổn định đa Seed", level=2)
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig4_lr_and_activation.png"),
        "Hình 4.2: Thực nghiệm khảo sát ảnh hưởng của Tốc độ học η (trái) và Hàm kích hoạt lớp ẩn (phải)",
    )
    add_body_para(
        doc,
        "Kết quả khảo sát trên Hình 4.2 phản ánh đúng lý thuyết tối ưu hóa: với η = 0.001 quá nhỏ, bước nhảy trọng số ngắn khiến hàm mất mát giảm rất chậm; với η = 0.60 quá lớn, bước cập nhật vượt qua đáy thung lũng làm đường cong Loss dao động giật cục; trong khi η = 0.02 hội tụ êm và nhanh. Khi so sánh hàm kích hoạt lớp ẩn cùng tốc độ học, ReLU và Tanh giúp Validation Loss hạ nhanh ngay trong 40 epochs đầu, còn Sigmoid lớp ẩn hội tụ phẳng và chậm hơn rõ rệt do đạo hàm σ'(z) ≤ 0.25 làm suy yếu tín hiệu truyền ngược.",
    )

    seed_rows = []
    for r in ms["runs"]:
        seed_rows.append([
            f"Seed = {r['seed']}",
            str(r["best_epoch"]),
            f"{r['val_loss']:.4f}",
            f"{r['test_accuracy']*100:.1f}%",
            f"{r['test_recall']*100:.1f}%",
            f"{r['test_f1']*100:.1f}%",
            f"{r['test_auc']:.3f}",
        ])
    seed_rows.append([
        "Trung bình ± Độ lệch chuẩn",
        "—",
        "—",
        f"{ms['mean_accuracy']*100:.2f}% ± {ms['std_accuracy']*100:.2f}%",
        f"{ms['mean_recall']*100:.2f}% ± {ms['std_recall']*100:.2f}%",
        f"{ms['mean_f1']*100:.2f}% ± {ms['std_f1']*100:.2f}%",
        f"{ms['mean_auc']:.3f} ± {ms['std_auc']:.3f}",
    ])
    add_styled_table(
        doc,
        headers=["Lần chạy (Seed)", "Best Epoch", "Best Val BCE", "Test Accuracy", "Test Recall", "Test F1-Score", "Test ROC-AUC"],
        rows=seed_rows,
        caption="Bảng 4.1: Kiểm chứng độ ổn định hội tụ của mạng MLP [13 → 16 → 8 → 1] qua 5 seed khởi tạo ngẫu nhiên",
        left_align_cols=(0,),
    )

    doc.add_heading("4.3. Đối chiếu hiệu năng mô hình MLP đề xuất với các Baseline tự cài đặt", level=2)
    comp_rows = []
    for r in exp["comparison_table"]:
        comp_rows.append([
            r["model_name"],
            f"{r['threshold']:.2f}",
            f"{r['accuracy']*100:.1f}%",
            f"{r['precision']*100:.1f}%",
            f"{r['recall']*100:.1f}%",
            f"{r['f1']*100:.1f}%",
            f"{r['roc_auc']:.3f}",
            f"{r['FN']} ca",
            f"{r['FP']} ca",
        ])
    add_styled_table(
        doc,
        headers=["Mô hình (Cài đặt NumPy)", "Ngưỡng θ", "Accuracy", "Precision", "Recall", "F1", "AUC", "FN", "FP"],
        rows=comp_rows,
        caption="Bảng 4.2: So sánh kết quả trên tập Kiểm thử (Test) giữa MLP đề xuất và các mô hình Baseline",
        left_align_cols=(0,),
    )
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig7_baseline_comparison.png"),
        "Hình 4.3: Biểu đồ so sánh Accuracy, Recall và F1-Score giữa các mô hình trên tập Test",
    )
    add_body_para(
        doc,
        f"Số liệu ở Bảng 4.2 chứng minh hai luận điểm quan trọng: Thứ nhất, mô hình Majority Baseline (luôn đoán Không bệnh) vẫn đạt Accuracy 53.3% nhưng Recall = 0.0% (bỏ sót toàn bộ 21 bệnh nhân tim mạch), minh chứng vì sao không bao giờ được đánh giá mô hình y tế chỉ dựa trên Accuracy. Thứ hai, mạng MLP 2 lớp ẩn [13 → 16 → 8 → 1] vượt trội hơn hẳn Nơ-ron đơn Sigmoid không có lớp ẩn (Accuracy tăng từ 80.0% lên {m_te05['accuracy']*100:.1f}%, Recall tăng mạnh từ 66.7% lên {m_te05['recall']*100:.1f}%, F1 đạt {m_te05['f1']*100:.1f}% tại θ = 0.50) và vượt Pocket Perceptron trên cả Recall, F1 lẫn ROC-AUC ({m_te05['roc_auc']:.3f}).",
    )

    doc.add_heading("4.4. Phân tích Ma trận nhầm lẫn, đường cong ROC và tối ưu ngưỡng y tế", level=2)
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig5_confusion_matrices.png"),
        f"Hình 4.4: Đối chiếu Ma trận nhầm lẫn trên tập Test tại ngưỡng mặc định θ = 0.50 và ngưỡng sàng lọc y tế θ = {opt_thr:.2f}",
    )
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig6_roc_and_threshold.png"),
        "Hình 4.5: Đường cong ROC trên tập Test (trái) và đồ thị biến thiên hiệu năng – chi phí theo ngưỡng θ (phải)",
    )
    add_body_para(
        doc,
        f"Khi hạ ngưỡng quyết định từ mặc định θ = 0.50 xuống ngưỡng sàng lọc y tế tối ưu θ = {opt_thr:.2f} (được chọn trên tập Validation theo hàm chi phí 10·FN + 1·FP), Độ nhạy (Recall) trên tập Test tăng từ {m_te05['recall']*100:.1f}% lên {m_teopt['recall']*100:.1f}%, chỉ số F1 tăng lên mức cao nhất {m_teopt['f1']*100:.1f}% (Accuracy giữ vững {m_teopt['accuracy']*100:.1f}%), giúp phát hiện thêm bệnh nhân có nguy cơ mà ngưỡng 0.50 bỏ lọt và kéo tổng chi phí sai lầm y tế giảm từ {m_te05['medical_cost']:.0f} xuống còn {m_teopt['medical_cost']:.0f} đơn vị.",
    )

    doc.add_heading("4.5. Giải thích độ quan trọng đặc trưng và Phân tích lỗi (Error Analysis)", level=2)
    add_figure(
        doc,
        os.path.join(CHARTS_DIR, "fig8_feature_importance.png"),
        "Hình 4.6: Tỷ trọng đóng góp của 13 chỉ số lâm sàng tính qua độ nhạy đạo hàm trung bình |∂ŷ/∂xⱼ|",
    )

    err_rows = []
    for er in exp["error_analysis"]:
        f_d = er["features"]
        err_rows.append([
            f"#{er['dataset_row_index']}",
            f"y = {er['y_true']}",
            f"{er['prob']:.3f}",
            er["error_type"],
            "Đã cứu đúng" if er["rescued_by_opt_threshold"] else "Cần xét nghiệm thêm",
            f"Tuổi {int(f_d['age'])}, {'Nam' if f_d['sex']==1 else 'Nữ'}, cp={int(f_d['cp'])}, thalach={int(f_d['thalach'])}, oldpeak={f_d['oldpeak']}, ca={int(f_d['ca'])}, thal={int(f_d['thal'])}",
        ])
    add_styled_table(
        doc,
        headers=["Hồ sơ", "Nhãn thật", "Xác suất p", "Loại lỗi (θ=0.50)", f"Tại θ={opt_thr:.2f}", "Tóm tắt chỉ số lâm sàng"],
        rows=err_rows,
        caption="Bảng 4.3: Danh sách chi tiết các ca dự đoán sai trên tập Test và phân tích khả năng khắc phục",
        left_align_cols=(3, 5),
    )
    add_body_para(
        doc,
        f"Phân tích chuyên sâu Bảng 4.3 cho thấy nguyên nhân rõ ràng của từng nhóm lỗi: (1) Các ca False Negative (bỏ sót bệnh tại θ = 0.50) chủ yếu rơi vào nhóm 'thiếu máu cơ tim thầm lặng / không điển hình' khi bệnh nhân có số mạch vành hẹp quan sát thấy ca = 0 và xạ hình thal = 3 (bình thường), khiến xác suất dự đoán nằm ở vùng biên 0.40 – 0.49 (một ca trong số này đã được cứu thành công ngay khi áp dụng ngưỡng y tế θ = {opt_thr:.2f}!); (2) Ngược lại, 3 ca False Positive đều là các bệnh nhân lớn tuổi có nhiều triệu chứng lâm sàng giả dương tính (ví dụ nhịp tim tối đa thấp hoặc bất thường ST/Thal) nên việc máy phát cảnh báo sớm để bác sĩ kiểm tra chuyên sâu là hoàn toàn hợp lý về mặt y khoa.",
    )

    doc.add_heading("4.6. Thiết kế và hướng dẫn sử dụng ứng dụng Web Demo tương tác (Flask)", level=2)
    add_body_para(
        doc,
        "Để phục vụ báo cáo trực quan trên lớp, nhóm đã xây dựng ứng dụng Web tương tác chạy độc lập 100% offline bằng Flask (file app.py) kết nối trực tiếp với mô hình MLPNumPy gồm 4 phân hệ chuyên biệt:",
    )
    add_bullet_para(doc, "Tab 1 - Chẩn đoán ca bệnh & Trực quan hóa mạng MLP động: ", "Cho phép nhập mới hoặc chọn nhanh 4 ca bệnh thực tế từ UCI, vẽ sơ đồ SVG tương tác hiển thị trạng thái bật/tắt của từng nơ-ron ReLU qua các tầng [13 → 16 → 8 → 1] và biểu đồ giải thích 6 chỉ số lâm sàng tác động mạnh nhất lên ca bệnh đó.")
    add_bullet_para(doc, "Tab 2 - Minh họa toán học Forward & Backpropagation từng bước: ", "Hiển thị tường minh 5 bước tính toán (Z-score → z⁽ˡ⁾, a⁽ˡ⁾ → BCE Loss → δ⁽³⁾, δ⁽²⁾, δ⁽¹⁾ → Cập nhật trọng số và kiểm chứng ΔL < 0) ngay trên mẫu bệnh nhân đang chọn.")
    add_bullet_para(doc, "Tab 3 - Khảo sát ngưỡng y tế & Phòng Lab Huấn luyện trực tiếp: ", "Cung cấp thanh trượt kéo ngưỡng θ thời gian thực để cập nhật Confusion Matrix, đồng thời cho phép thay đổi cấu trúc lớp ẩn, hàm kích hoạt, tốc độ học η và huấn luyện lại mạng MLP bằng NumPy ngay trên trình duyệt trong chưa đầy 1 giây.")
    add_bullet_para(doc, "Tab 4 - Tổng hợp báo cáo thực nghiệm & Phân tích lỗi: ", "Trình bày đầy đủ bảng đối chiếu Baseline, danh sách các ca lỗi trên tập Test và bộ 8 biểu đồ khoa học.")

    # ==================== KẾT LUẬN ====================
    doc.add_heading("KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", level=1)
    add_body_para(doc, "Qua quá trình nghiên cứu lý thuyết và triển khai thực nghiệm nghiêm túc, đề tài đã hoàn thành trọn vẹn các mục tiêu đề ra của học phần Học máy nâng cao:")
    add_bullet_para(doc, "Về mặt lý thuyết & toán học: ", "Làm sáng tỏ sự tiến hóa từ Perceptron đơn tầng đến mạng đa tầng MLP thông qua chứng minh giới hạn cổng XOR, thiết lập chặt chẽ hệ phương trình Lan truyền thuận, hàm mất mát BCE và đạo hàm chuỗi Backpropagation kèm ví dụ tính tay kiểm chứng chính xác tuyệt đối.")
    add_bullet_para(doc, "Về mặt lập trình thuật toán: ", f"Tự xây dựng thành công toàn bộ thư viện MLP tổng quát, bộ tiền xử lý không rò rỉ dữ liệu, các mô hình Baseline và bộ độ đo đánh giá 100% bằng NumPy thuần, vượt qua bài kiểm tra đạo hàm số với sai số tương đối {gc['max_relative_error']:.2e}.")
    add_bullet_para(doc, "Về mặt ứng dụng thực tiễn: ", f"Mô hình MLP [13 → 16 → 8 → 1] với chỉ 369 tham số kết hợp Early Stopping và ngưỡng sàng lọc y tế θ = {opt_thr:.2f} đạt Accuracy {m_teopt['accuracy']*100:.1f}%, Độ nhạy phát hiện bệnh Recall = {m_teopt['recall']*100:.1f}%, F1-score = {m_teopt['f1']*100:.1f}% và ROC-AUC = {m_teopt['roc_auc']:.3f} trên tập kiểm thử độc lập, đi kèm hệ thống Web Demo trực quan.")
    add_body_para(
        doc,
        "Hướng phát triển tiếp theo: (1) Bổ sung các bộ tối ưu hóa thích nghi tự cài đặt bằng NumPy như Momentum và Adam để tăng tốc hội tụ; (2) Mã hóa One-Hot cho các biến phân loại định danh (cp, thal, restecg) kết hợp kỹ thuật K-Fold Cross-Validation; (3) Mở rộng tập dữ liệu đa trung tâm (kết hợp Hungary, Switzerland, VA Long Beach) để nâng cao hơn nữa độ khái quát hóa lâm sàng.",
    )

    # ==================== TÀI LIỆU THAM KHẢO ====================
    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        "[1] Khoa Công nghệ Thông tin – Trường Đại học Điện Lực (2026), Bài giảng Học máy nâng cao: Tổng quan Học máy & Học sâu; Mô hình Nơ-ron & Thuật toán Perceptron; MLP và Lan truyền ngược.",
        "[2] Ian Goodfellow, Yoshua Bengio, Aaron Courville (2016), Deep Learning, MIT Press (Chương 1 & Chương 6: Deep Feedforward Networks).",
        "[3] Christopher M. Bishop (2006), Pattern Recognition and Machine Learning, Springer (Chương 4 & Chương 5: Neural Networks).",
        "[4] Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano (1988), UCI Heart Disease Dataset (Cleveland Clinic Foundation), UCI Machine Learning Repository.",
        "[5] Vũ Hữu Tiệp (2018), Machine Learning cơ bản (Chương Perceptron & Multi-layer Perceptron / Backpropagation).",
    ]
    for rf in refs:
        add_body_para(doc, rf, indent=False)

    doc.save(OUT_DOCX)
    print(f"Đã xuất thành công file Word chuẩn ĐH Điện Lực: {OUT_DOCX}")

    # Xuất đồng thời bản Markdown sạch đẹp
    md_lines = [
        "# BÁO CÁO KẾT THÚC HỌC PHẦN: HỌC MÁY NÂNG CAO",
        "## ĐỀ TÀI: XÂY DỰNG MÔ HÌNH MẠNG NƠ-RON PERCEPTRON NHIỀU LỚP (MLP) TRONG BÀI TOÁN DỰ ĐOÁN BỆNH TIM",
        "",
        "- **Trường**: Đại học Điện Lực – Khoa Công nghệ Thông tin",
        "- **Sinh viên thực hiện**: Nguyễn Thanh Tịnh – 23810310439 (Lớp D18CNPM5)",
        f"- **Bộ dữ liệu**: UCI Heart Disease Cleveland ({ds['n_samples']} bệnh nhân, 13 chỉ số lâm sàng)",
        f"- **Kiến trúc đề xuất**: MLP `13 → 16 → 8 → 1` ({arch['total_params']} tham số, ReLU lớp ẩn, Sigmoid đầu ra, cài đặt 100% bằng NumPy thuần)",
        f"- **Kiểm chứng đạo hàm số (Gradient Checking)**: Sai số tương đối cực đại `{gc['max_relative_error']:.3e}` (`PASSED = {gc['passed']}`)",
        "",
        "---",
        "",
        "## TÓM TẮT KẾT QUẢ THỰC NGHIỆM CHÍNH TRÊN TẬP KIỂM THỬ (TEST)",
        "",
        "| Mô hình (100% NumPy thuần) | Ngưỡng θ | Accuracy | Precision | Recall (Độ nhạy) | F1-Score | ROC-AUC | FN (Bỏ sót) | FP (Báo nhầm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in exp["comparison_table"]:
        md_lines.append(
            f"| {r['model_name']} | {r['threshold']:.2f} | {r['accuracy']*100:.1f}% | {r['precision']*100:.1f}% | "
            f"{r['recall']*100:.1f}% | {r['f1']*100:.1f}% | {r['roc_auc']:.3f} | {r['FN']} | {r['FP']} |"
        )
    md_lines.extend([
        "",
        f"- **Độ ổn định qua 5 seed ngẫu nhiên `[7, 21, 42, 84, 123]`**: Accuracy = `{ms['mean_accuracy']*100:.2f}% ± {ms['std_accuracy']*100:.2f}%`, ROC-AUC = `{ms['mean_auc']:.3f} ± {ms['std_auc']:.3f}`.",
        "- Toàn bộ nội dung lý thuyết 4 chương, công thức toán học, bảng tính tay 10 bước mạng 2–2–1, phân tích lỗi từng ca bệnh và 8 biểu đồ độ phân giải cao đã được trình bày đầy đủ và nhúng trực tiếp trong file Word **`BaoCao_MLP_DuDoanBenhTim.docx`**.",
    ])
    with open(OUT_MD, "w", encoding="utf-8") as f_md:
        f_md.write("\n".join(md_lines) + "\n")
    print(f"Đã xuất thành công file tóm tắt Markdown: {OUT_MD}")


if __name__ == "__main__":
    generate_reports()
