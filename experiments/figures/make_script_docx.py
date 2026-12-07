"""Build the 7-minute English presentation script as a .docx (numeric, plain wording).

Revision 2 rules from the user:
- Use digits everywhere a number exists (73%, not "seventy-three percent").
- Replace every academic/technical term with plain words a non-expert reads once
  and understands ("hand-written formula", "learned scorer", "circle baseline").
- Keep the 7-minute structure, bracketed figure notes, and pacing notes.
"""

from docx import Document
from docx.shared import Pt, RGBColor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "presentation_script_7min.docx"

INK = RGBColor(0x1A, 0x23, 0x32)
BLUE = RGBColor(0x2E, 0x5E, 0xAA)
GREY = RGBColor(0x9A, 0xA3, 0xAF)

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)


def title(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = INK


def slide_heading(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(13)
    run.font.color.rgb = BLUE


def stage(text):
    p = doc.add_paragraph()
    run = p.add_run(f"[{text}]")
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = GREY


def speak(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    run.font.size = Pt(11)


def brief(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.color.rgb = GREY


title("PACE — Recommending Areas Worth Walking")
stage("Opening. About 20 seconds. The first slide (A1) is already on screen.")

slide_heading("1. The problem (Slide: A1 overview)")
speak("Here is a question we all ask: I have 1 free hour near here — where is the good "
      "stretch to walk around, and how long do I need? Today's tools answer a different "
      "question. Maps rank single shops. Route planners draw a fixed line from A to B. "
      "None of them tells you where a nice, walkable district begins and ends.")
speak("PACE answers exactly this. It recommends an AREA: a connected district with a "
      "clear boundary, a theme, and an honest walking time. It is built only from free "
      "map data, and its quality is checked against real human judgments. On this slide: "
      "map data at the top, 1 scoring step in the middle where 3 methods compete, and the "
      "area-growth engine that respects your time budget.")
brief("(Point once along the A1 boxes: data -> blocks -> scoring fork -> growth -> output. Do not read them.)")

stage("Transition: 'So how does a recommendation actually get made?' Move quickly — about 60 seconds for the method.")

slide_heading("2. How a recommendation is made (Slides: A2, then C1)")
speak("Manhattan is cut into about 5,600 blocks by the streets themselves. Every shop "
      "and building belongs to its block. From your starting point, the system grows an "
      "area step by step. Each step it asks 2 questions about the next block: how much "
      "fun does it add, and how many extra meters do I have to walk? It keeps a block "
      "only when the fun is worth the walking. The street network sets a hard limit: "
      "the full loop inside the final area must fit your time budget at a slow walking "
      "speed of 4.5 km per hour. The result is an irregular, connected boundary — not a "
      "circle, not a blob.")
brief("(A2 left panel: walk through the 5-step loop with your hand. Right panel: 1 area growing. 10 seconds max.)")
speak("The key design choice is: what number means 'fun to browse'? 3 candidates "
      "competed. First, a hand-written formula — count the shops, check how packed they "
      "are, reward a good mix of different shop types. Second, a computer-learned scorer "
      "trained on 93 blocks that humans had rated. Third, the official "
      "business-district boundaries, used exactly as drawn.")
brief("(C1: 3 columns side by side. Name each in 1 sentence; the blue column is the winner — say it now, prove it next.)")

stage("Transition: 'Which one is actually good? We ran an exam.' This is the core — about 2 minutes. Slow down here.")

slide_heading("3. The evaluation (Slides: B1, B3, then C3)")
speak("We could not grade the system with its own data — recommending shops and then "
      "counting shops proves nothing. So we built an independent exam. 2 people looked "
      "at street photos of 122 blocks and answered 1 simple question: is this a block "
      "people enjoy browsing, or a block with nothing worth stopping for? They never "
      "saw any recommendation. When both clearly agreed, the label counted — and on the "
      "2 clear cases, 'fun to browse' vs 'nothing here', they agreed 97% to 100% of "
      "the time. These labels were locked before any scoring started.")
brief("(B1: our photo locations across 3 windows — 1 positive-heavy, 1 mixed, 1 deliberately negative. Say only: 'we covered whole windows, not just shopping streets.' B3: label quality — pass in 5 seconds.)")
speak("Then we ran the exam: 122 identical queries — same start, same theme, same "
      "30-minute budget. The measure is simple: of the labeled blocks a method "
      "captures, what share is actually fun to browse? We call this precision.")
brief("(C3: the boxplot. Let the audience read the 2 means themselves; you narrate the gap.)")
speak("The hand-written formula reaches 73%. A same-size circle drawn blindly around "
      "the start gets 68%. And picking blocks at random inside the walking range would "
      "give 66%. So the honest summary: the formula earns +7 points of real skill, not "
      "luck. The learned scorer looked good near its training blocks, but on new "
      "neighborhoods it fell apart — on the Upper West Side it was no better than a "
      "coin flip — and once plugged into the engine, it changed nothing in 81 of 94 "
      "queries. The official district boundaries? There were 0 official districts in "
      "either test window — which is itself a finding: the good places often have no "
      "official boundary at all.")

stage("Transition: 'Those were the averages. Here is what failure looks like.' About 90 seconds. Keep energy up — this is the honest part.")

slide_heading("4. What the failures look like (Slides: D1, E2, F2)")
speak("The breakdown: by theme, the biggest win is bookstores (+18 points over the "
      "circle). By area, the 2 positive windows hold 80% to 85%, while the deliberately "
      "negative window scores 0%. That 0 exposes a real defect: from a purely "
      "residential start, the system still recommends a thin strip of shops instead of "
      "saying 'nothing worth browsing here.' 16 queries, 16 forced answers, 0 honest "
      "refusals. The fix is known — a minimum quality bar — and it is written down as "
      "next work, because we do not ship a fix we have not re-tested.")
brief("(D1: 3 small panels; point at the rightmost — the 0-refusal bar. E2: the same labels as a heat map; the negative window is visibly pale. F2: the learned scores fading across windows — 'you can see it stop working with your own eyes.')")

stage("Transition: 'So this is what the finished product looks like.' Last stretch — about 90 seconds, then land.")

slide_heading("5. The result in use (Slides: E1, then live demo or screenshot)")
speak("Here is the winner at work. In SoHo, from 1 shopping query, the recommended "
      "boundary — the blue line — sits exactly on the blocks humans called fun to "
      "browse, and keeps the boring blocks outside. This is the exam question answered "
      "visually: the area knows where the good stretch ends.")
speak("The system runs today as a local web app for all of Manhattan. You click a "
      "start, pick a theme and a time budget, and it draws the boundary, marks which "
      "shops are open at your chosen time, and can draft an optional visiting plan. "
      "Everything runs locally — no account, no tracking.")
brief("(Live demo: 1 query, 1 result, stop talking while it renders. If no demo: show the day/night screenshots.)")

slide_heading("6. Close (10 seconds)")
speak("In summary: recommend areas, not single shops or fixed routes. A simple "
      "hand-written formula beats the learned one — 73% vs a 66% baseline, proven on a "
      "frozen human exam of 122 blocks. 1 known defect, 1 registered fix. Thank you — "
      "I am happy to take questions.")

doc.add_paragraph()
stage("Timing checkpoints: 0:20 end of problem · 1:30 after method · 3:30 after evaluation core · 5:00 after failures · 6:30 close. If running long: compress the method section first — never the evaluation.")

doc.save(OUT)
print(f"saved {OUT}")
