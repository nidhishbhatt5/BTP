"""Create a five-slide presentation from the Hetero-Designer paper.

Run from the BTP directory:
    python create_hetero_designer_ppt.py

Output:
    Hetero_Designer_Automated_Paper.pptx
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


OUT = Path(__file__).resolve().parent / "Hetero_Designer_Automated_Paper.pptx"

NAVY = RGBColor(12, 27, 48)
INK = RGBColor(28, 42, 58)
MUTED = RGBColor(91, 108, 126)
CYAN = RGBColor(47, 178, 190)
ORANGE = RGBColor(239, 137, 67)
PALE_BLUE = RGBColor(226, 243, 246)
PALE_ORANGE = RGBColor(252, 237, 220)
PALE_GRAY = RGBColor(243, 246, 248)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(72, 157, 110)


def set_background(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False,
             font="Aptos", align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.02)
    frame.margin_bottom = Inches(0.02)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_rich_bullets(slide, items, x, y, w, h, size=18, color=INK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        paragraph.space_after = Pt(10)
        paragraph.bullet = True
    return box


def add_title(slide, section, subtitle=None):
    add_text(slide, section.upper(), 0.65, 0.38, 2.5, 0.28, 10, CYAN, True)
    add_text(slide, section, 0.62, 0.72, 11.2, 0.65, 29, NAVY, True)
    if subtitle:
        add_text(slide, subtitle, 0.66, 1.42, 11.2, 0.38, 13, MUTED)
    line = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.65), Inches(1.92), Inches(12.0), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = CYAN
    line.line.fill.background()


def add_footer(slide, number):
    add_text(slide, "Hetero-Designer | Automated Design of Multi-Agent Systems with Heterogeneous LLMs", 0.65, 7.12, 10.6, 0.18, 8, MUTED)
    add_text(slide, str(number), 12.15, 7.08, 0.45, 0.22, 9, MUTED, align=PP_ALIGN.RIGHT)


def add_card(slide, title, body, x, y, w, h, fill=PALE_BLUE, accent=CYAN):
    card = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = accent
    card.line.width = Pt(1.3)
    add_text(slide, title, x + 0.18, y + 0.15, w - 0.36, 0.3, 14, NAVY, True)
    add_text(slide, body, x + 0.18, y + 0.54, w - 0.36, h - 0.66, 12, INK)
    return card


def add_flow_box(slide, text, x, y, w, h, fill, line=CYAN, size=12):
    box = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = line
    box.line.width = Pt(1.4)
    add_text(slide, text, x + 0.08, y + 0.08, w - 0.16, h - 0.16, size, NAVY, True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    return box


def add_arrow(slide, x1, y1, x2, y2, color=ORANGE):
    arrow = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    arrow.line.color.rgb = color
    arrow.line.width = Pt(2.2)
    arrow.line.end_arrowhead = True
    return arrow


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank)
    set_background(slide, NAVY)
    add_text(slide, "HETERO-DESIGNER", 0.72, 0.72, 8.2, 0.45, 16, CYAN, True)
    add_text(slide, "Automated Design of Multi-Agent Systems with Heterogeneous LLMs", 0.68, 1.42, 11.8, 1.25, 34, WHITE, True)
    add_text(slide, "Paper briefing: background, motivation, problem, challenges, and proposed solution", 0.72, 3.02, 9.7, 0.5, 17, RGBColor(204, 221, 231))
    add_card(slide, "Core idea", "Replace one-size-fits-all MAS design with a query-adaptive DAG that chooses both the LLM and role for each agent.", 0.72, 4.25, 5.8, 1.45, RGBColor(22, 49, 75), CYAN)
    add_card(slide, "Paper signal", "Hetero-Designer reports 95.92% GSM8K accuracy and a strong accuracy-cost trade-off in the paper's experiments.", 6.8, 4.25, 5.8, 1.45, RGBColor(58, 48, 45), ORANGE)
    add_text(slide, "Based on 8598_Hetero_Designer_Automated.pdf", 0.72, 6.8, 6.0, 0.2, 10, RGBColor(165, 190, 205))
    add_footer(slide, 1)

    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Background", "Why multi-agent topology design matters")
    add_card(slide, "Multi-agent systems", "Several LLM agents collaborate through a directed graph. Each node has an LLM, a role, state, and optional tools; edges define information flow.", 0.72, 2.35, 3.75, 2.0, PALE_BLUE, CYAN)
    add_card(slide, "Topology is the control surface", "Chain, tree, complete-graph, and debate structures change reasoning quality, redundancy, latency, and token cost.", 4.78, 2.35, 3.75, 2.0, PALE_ORANGE, ORANGE)
    add_card(slide, "From homogeneous to heterogeneous", "Existing automated MAS work often lets one LLM drive every node. Heterogeneous MAS instead combines different model capabilities and specialized roles.", 8.84, 2.35, 3.75, 2.0, PALE_GRAY, GREEN)
    add_text(slide, "ADHM = Automated Design of Heterogeneous-LLM-based Multi-Agent Systems", 1.05, 5.15, 11.1, 0.62, 23, NAVY, True, align=PP_ALIGN.CENTER)
    add_text(slide, "The paper frames topology, model assignment, and role assignment as one coupled design problem.", 1.1, 5.86, 11.0, 0.35, 14, MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, 2)

    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Motivation", "Why automate heterogeneous MAS design?")
    add_rich_bullets(slide, [
        "Homogeneous agents limit reasoning diversity and can create redundant collaboration patterns.",
        "A lightweight heterogeneous MAS can outperform a larger homogeneous system while using fewer tokens.",
        "Different queries need different combinations of model capability, role expertise, and communication structure.",
        "A learned designer can target the performance-cost trade-off instead of over-engineering every query.",
    ], 0.85, 2.35, 7.0, 3.8, 18)
    add_card(slide, "Paper's design objective", "Maximize task performance while penalizing token/API cost. The desired system is accurate, economical, and adaptable to new LLMs and roles.", 8.35, 2.45, 4.1, 2.35, PALE_ORANGE, ORANGE)
    add_text(slide, "Performance + diversity + cost efficiency", 8.5, 5.35, 3.8, 0.7, 22, NAVY, True, align=PP_ALIGN.CENTER)
    add_footer(slide, 3)

    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Problem Studied", "Formalizing query-conditioned Hetero-MAS synthesis")
    add_text(slide, "Given a query Q, an LLM pool M, and a role pool R, learn:", 0.82, 2.25, 7.2, 0.35, 18, INK, True)
    formula = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.82), Inches(2.83), Inches(5.0), Inches(1.05))
    formula.fill.solid(); formula.fill.fore_color.rgb = NAVY; formula.line.color.rgb = CYAN
    add_text(slide, "f : (Q, M, R) -> G = (V, E)", 1.05, 3.08, 4.55, 0.45, 24, WHITE, True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, "G is a directed acyclic graph. Each node jointly selects an LLM m_i and role r_i; each edge carries predecessor output to a later agent.", 0.9, 4.25, 5.0, 1.25, 16, INK)
    add_card(slide, "Node decision", "Which LLM-role pair should be added next? An END token allows adaptive termination.", 6.35, 2.35, 2.8, 2.0, PALE_BLUE, CYAN)
    add_card(slide, "Edge decision", "Which existing agents should connect to the new node? This determines the information-flow topology.", 9.45, 2.35, 2.8, 2.0, PALE_ORANGE, ORANGE)
    add_card(slide, "Objective", "Balance success probability P(G | Q) against execution cost C(G; Q), with cost-aware learning and evaluation.", 6.35, 4.75, 5.9, 1.35, PALE_GRAY, GREEN)
    add_footer(slide, 4)

    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Challenges", "The design space is coupled, dynamic, and expensive")
    add_card(slide, "1. Rigid topology", "Predefined chains, trees, or complete graphs cannot adapt structure to the nuances of each query.", 0.75, 2.35, 2.85, 2.25, PALE_ORANGE, ORANGE)
    add_card(slide, "2. Hidden correlations", "Static text embeddings miss the interplay among query difficulty, LLM capabilities, and role expertise.", 3.82, 2.35, 2.85, 2.25, PALE_BLUE, CYAN)
    add_card(slide, "3. Joint decisions", "Topology, model selection, and role assignment are not independent; local choices affect downstream graph quality.", 6.89, 2.35, 2.85, 2.25, PALE_GRAY, GREEN)
    add_card(slide, "4. Exploration cost", "Successful topologies are sparse. Training must discover useful strategies without spending tokens on unnecessarily large MAS.", 9.96, 2.35, 2.6, 2.25, PALE_ORANGE, ORANGE)
    add_text(slide, "The central technical question: how can a designer represent these dependencies and generate a valid DAG step by step?", 1.0, 5.45, 11.4, 0.65, 22, NAVY, True, align=PP_ALIGN.CENTER)
    add_footer(slide, 5)

    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Proposed Solution", "Hetero-Designer: contextual representations plus autoregressive graph generation")

    y = 2.25
    boxes = [
        ("Query +\nLLM pool +\nRole pool", 0.72, 1.35, PALE_GRAY, GREEN),
        ("Semantic\nEncoder\nMiniLM", 2.35, 1.35, PALE_BLUE, CYAN),
        ("BSFormer\nLLM-star <-> Role-star\nattention + cross-attention", 4.08, 1.35, PALE_ORANGE, ORANGE),
        ("Autoregressive\nGraph Generator\nGRU graph state", 7.0, 1.35, PALE_BLUE, CYAN),
        ("Hetero-MAS\nDAG execution\nanswer + cost", 10.05, 1.35, PALE_GRAY, GREEN),
    ]
    for text, x, w, fill, line in boxes:
        add_flow_box(slide, text, x, y, w, 1.15, fill, line, 11 if w < 2 else 12)
    add_arrow(slide, 2.08, 2.82, 2.33, 2.82)
    add_arrow(slide, 3.78, 2.82, 4.05, 2.82)
    add_arrow(slide, 6.8, 2.82, 6.97, 2.82)
    add_arrow(slide, 9.82, 2.82, 10.02, 2.82)

    add_flow_box(slide, "Node Predictor\nchoose (LLM, role)\nor END", 7.05, 3.95, 2.15, 0.95, PALE_BLUE, CYAN, 11)
    add_flow_box(slide, "Edge Predictor\nchoose incoming\nconnections", 9.5, 3.95, 2.15, 0.95, PALE_ORANGE, ORANGE, 11)
    add_arrow(slide, 8.08, 3.42, 8.08, 3.9, CYAN)
    add_arrow(slide, 9.2, 4.42, 9.47, 4.42, ORANGE)
    add_arrow(slide, 10.58, 4.9, 10.58, 5.28, GREEN)
    add_text(slide, "repeat until END or maximum agents", 7.1, 5.25, 4.6, 0.25, 10, MUTED, align=PP_ALIGN.CENTER)

    add_card(slide, "Training strategy", "Cold-start: retain successful sampled topologies for supervised initialization. RL: sample multiple strategies and optimize success minus cost with replay from current, historical, and cold-start trajectories.", 0.75, 5.45, 6.0, 1.0, PALE_GRAY, GREEN)
    add_card(slide, "Reported outcome", "Hetero-Designer: 95.92 GSM8K accuracy, 79.52 MATH accuracy, and lower cost than key router baselines in the paper's main results.", 6.95, 5.45, 5.6, 1.0, PALE_ORANGE, ORANGE)
    add_footer(slide, 6)

    prs.save(OUT)
    print(f"Created: {OUT}")


if __name__ == "__main__":
    build_deck()
