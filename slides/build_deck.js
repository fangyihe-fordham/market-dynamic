// Build the FOMC liquidity talk deck from reports/report.md.
// Every figure comes from reports/figures (cropped by crop_figures.py); every number from reports/report.md or reports/tables.
// Run: NODE_PATH=<dir with pptxgenjs> node slides/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "reports", "figures", "analysis");
const IMG = path.join(HERE, "img");
const OUT = path.join(HERE, "fomc_liquidity_talk.pptx");

const THEME = {
  name: "FOMC Order Book",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "0F1B2D", lt2: "F1F4F8",
    accent1: "E0592A", // drain / Q1 orange
    accent2: "2B7BD8", // figure blue / Q2
    accent3: "2E9E7F", // solid
    accent4: "D99A1B", // suggestive
    accent5: "8A94A6", // not supported / muted
    accent6: "5B6B82",
    hlink: "2B7BD8", folHlink: "5B6B82",
  },
};
const H = THEME.colors; // hex, only where pptxgenjs needs hex

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Fed announcements and the CME order book";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.0, fontSize: 20, color: "CADCF5", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.82, w: 12.1, h: 0.8, fontSize: 30, bold: true, color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.25, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: H.accent5, align: "right" },
});

// ---------- helpers ----------
const SECTIONS = {
  setup: { label: "SETUP", color: C.accent6 },
  q1: { label: "Q1 · LIQUIDITY", color: C.accent1 },
  q2: { label: "Q2 · A LEAK?", color: C.accent2 },
  wrap: { label: "WRAP-UP", color: C.text2 },
};
let n = 0;
function content(sec, sectionTitle, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  const t = SECTIONS[sec];
  const w = 0.22 + t.label.length * 0.105;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 0.38, w, h: 0.32, rectRadius: 0.16, fill: { color: t.color }, line: { type: "none" }, objectName: "Section tag" });
  s.addText(t.label, { x: 0.6, y: 0.38, w, h: 0.32, fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, charSpacing: 1, isTextBox: true, objectName: "Section tag text" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  n++;
  return s;
}
function source(s, txt) {
  s.addText("Source: " + txt, { x: 0.6, y: 6.95, w: 10.5, h: 0.3, fontSize: 10, color: C.accent5, margin: 0, isTextBox: true, objectName: "Source" });
}
function img(s, file, x, y, w, h, alt) {
  s.addImage({ path: file, x, y, w, h, altText: alt, objectName: alt });
}
function fitW(pxW, pxH, w) { return w * pxH / pxW; }
function fitH(pxW, pxH, h) { return h * pxW / pxH; }
function bullets(s, items, opt) {
  s.addText(items.map((it, i) => ({ text: it, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1 } })),
    Object.assign({ fontSize: 16, color: C.text1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true }, opt));
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: name });
}
const chartBase = () => ({
  catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent6,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, legendFontSize: 12,
  valGridLine: { color: "E3E7ED", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, valAxisLineShow: false,
});

// ========== 1. Title ==========
pres.addSection({ title: "Setup" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Setup" });
  s.addText("What happens to the order book when the Fed speaks", { placeholder: "title" });
  s.addText("Liquidity and order flow in 12 CME futures around 34 FOMC statements, 2022–2026", { placeholder: "body" });
  // timeline motif
  const y = 5.9;
  s.addShape(pres.shapes.LINE, { x: 0.8, y, w: 11.7, h: 0, line: { color: C.accent6, width: 1.5 }, objectName: "Timeline" });
  [["13:30", 0.8 + 11.7 * 0.0], ["14:00 statement", 0.8 + 11.7 * 0.5], ["14:30 press conference", 0.8 + 11.7 * 1.0]].forEach(([lab, x], i) => {
    s.addShape(pres.shapes.OVAL, { x: x - 0.09, y: y - 0.09, w: 0.18, h: 0.18, fill: { color: i === 1 ? C.accent1 : C.accent6 }, line: { type: "none" }, objectName: "Timeline dot" });
    s.addText(lab, { x: i === 2 ? x - 3 : (i === 1 ? x - 1.5 : x), y: y + 0.15, w: 3, h: 0.35, fontSize: 14, color: "CADCF5", align: i === 2 ? "right" : (i === 1 ? "center" : "left"), margin: 0, isTextBox: true });
  });
  s.addNotes("Hi everyone. This talk is about what happens in futures markets around a Fed announcement. We looked at 34 Fed meetings and 12 CME futures contracts, and asked two simple questions. I'll give you the answers first, then the evidence.");
  n++;
}

// ========== 2. Two questions ==========
{
  const s = content("setup", "Setup", "Two questions about the minutes around 2:00 p.m.",
    "At 2 p.m. Eastern, the Fed releases its rate decision. Question one: do market makers pull their orders before then? How much, how early, and how fast do they return? Question two: does trading in the 20 minutes before 2 p.m. hint at which way the news will go? That could point to a leak.");
  // timeline 12:30 -> 15:30
  const x0 = 0.9, x1 = 12.4, y = 4.7;
  const X = (min) => x0 + (x1 - x0) * (min - 750) / 180; // minutes since midnight, 12:30=750
  s.addShape(pres.shapes.LINE, { x: x0, y, w: x1 - x0, h: 0, line: { color: C.accent6, width: 2 }, objectName: "Timeline" });
  // Q2 window 13:40-14:00
  s.addShape(pres.shapes.RECTANGLE, { x: X(820), y: y - 0.55, w: X(840) - X(820), h: 0.55, fill: { color: C.accent2, transparency: 20 }, line: { type: "none" }, objectName: "Q2 window" });
  s.addText("Q2 window\n13:40–14:00", { x: X(820) - 1.6, y: y - 1.25, w: 1.75, h: 0.65, fontSize: 12, color: C.accent2, bold: true, align: "right", margin: 0, isTextBox: true });
  // Q1 span 13:00-15:30 (bracket)
  s.addShape(pres.shapes.RECTANGLE, { x: X(840), y: y, w: X(930) - X(840), h: 0.12, fill: { color: C.accent1, transparency: 30 }, line: { type: "none" }, objectName: "Recovery span" });
  const ticks = [[750, "12:30"], [780, "13:00"], [810, "13:30"], [840, "14:00"], [870, "14:30"], [900, "15:00"], [930, "15:30"]];
  ticks.forEach(([m, lab]) => {
    s.addShape(pres.shapes.LINE, { x: X(m), y: y - 0.1, w: 0, h: 0.2, line: { color: C.accent6, width: 1.5 }, objectName: "Tick" });
    s.addText(lab, { x: X(m) - 0.5, y: y + 0.2, w: 1, h: 0.3, fontSize: 12, color: C.accent6, align: "center", margin: 0, isTextBox: true });
  });
  s.addShape(pres.shapes.OVAL, { x: X(840) - 0.14, y: y - 0.14, w: 0.28, h: 0.28, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Statement" });
  s.addText("Statement", { x: X(840) - 0.8, y: y + 0.5, w: 1.6, h: 0.3, fontSize: 13, bold: true, color: C.accent1, align: "center", margin: 0, isTextBox: true });
  s.addText("Press conference", { x: X(870) - 1, y: y + 0.5, w: 2, h: 0.3, fontSize: 13, bold: true, color: C.text1, align: "center", margin: 0, isTextBox: true });
  s.addText("Treasury auctions\n(on some normal days)", { x: X(780) - 1.1, y: y + 0.5, w: 2.2, h: 0.55, fontSize: 12, color: C.accent6, align: "center", margin: 0, isTextBox: true });
  // question cards
  card(s, 0.6, 1.85, 5.9, 1.25, "Q1 card");
  s.addText([{ text: "Q1  ", options: { bold: true, color: C.accent1 } }, { text: "Do market makers pull their orders before 2:00? How much, how early, how fast do they return?" }],
    { x: 0.85, y: 1.95, w: 5.45, h: 1.05, fontSize: 16, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  card(s, 6.85, 1.85, 5.9, 1.25, "Q2 card");
  s.addText([{ text: "Q2  ", options: { bold: true, color: C.accent2 } }, { text: "Does order flow before 2:00 predict the direction of the surprise (a sign of a leak)?" }],
    { x: 7.1, y: 1.95, w: 5.45, h: 1.05, fontSize: 16, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addText("All times US Eastern", { x: 0.6, y: 6.5, w: 4, h: 0.3, fontSize: 11, color: C.accent5, margin: 0, isTextBox: true });
}

// ========== 3. Short answers ==========
{
  const s = content("setup", "Setup", "The short answers",
    "Here are the short answers. One: yes, liquidity drains away, and a lot of it. In SOFR futures, only about a fifth of the usual orders are left at the best price. Two: we found no sign that trading before 2 p.m. predicts the news. But, as I'll show, our test can only catch fairly large effects.");
  [[0.6, "Q1", C.accent1, "Yes — a lot", "Depth at the best price falls to 18–56% of a normal day in rate futures and the S&P 500 E-mini, and is still under half by 3:30 p.m."],
   [6.85, "Q2", C.accent2, "Not in our data", "Order flow before 2:00 does not predict the surprise or the price move. But with 34 meetings, only large effects are detectable."]]
    .forEach(([x, q, col, head, body]) => {
      card(s, x, 1.95, 5.9, 4.3, q + " answer card");
      s.addShape(pres.shapes.OVAL, { x: x + 0.4, y: 2.35, w: 0.9, h: 0.9, fill: { color: col }, line: { type: "none" }, objectName: q + " badge" });
      s.addText(q, { x: x + 0.4, y: 2.35, w: 0.9, h: 0.9, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(head, { x: x + 0.4, y: 3.5, w: 5.1, h: 0.8, fontSize: 34, bold: true, color: col, margin: 0, isTextBox: true });
      s.addText(body, { x: x + 0.4, y: 4.4, w: 5.1, h: 1.6, fontSize: 17, color: C.text1, valign: "top", margin: 0, isTextBox: true });
    });
}

// ========== 4. Data ==========
{
  const s = content("setup", "Setup", "Data: every order on CME, 34 Fed meetings",
    "We cover 34 Fed meetings, July 2022 to September 2026, and 12 CME contracts: short-term rate futures, Treasury futures, and the S&P 500 and Nasdaq E-minis. 2018 to 2021 is missing because our data access was cut off, not by choice.");
  const stats = [["34", "Fed meetings", "Jul 2022 – Sep 2026"], ["12", "futures contracts", "rates, Treasuries, stocks"], ["5", "normal days", "per meeting, for comparison"], ["3 h", "window", "12:30 – 15:30 ET"]];
  stats.forEach(([big, lab, sub], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.9, 2.82, 2.0, "Stat " + lab);
    s.addText(big, { x: x + 0.25, y: 2.0, w: 2.4, h: 0.95, fontSize: 48, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(lab, { x: x + 0.25, y: 2.95, w: 2.4, h: 0.4, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(sub, { x: x + 0.25, y: 3.35, w: 2.4, h: 0.4, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true });
  });
  const groups = [["Short-term rates", "SOFR futures (SR3, next 4 quarters)\nFed funds futures (ZQ, 2 months)"], ["Treasury futures", "2-year ZT · 5-year ZF\n10-year ZN · 30-year ZB"], ["Stock index futures", "S&P 500 E-mini (ES)\nNasdaq-100 E-mini (NQ)"]];
  groups.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.1;
    s.addText(h, { x, y: 4.3, w: 3.8, h: 0.4, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(b, { x, y: 4.72, w: 3.8, h: 0.8, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addText("Gap: 2018–2021 is missing because data access was interrupted, not by design.", { x: 0.6, y: 5.95, w: 12.1, h: 0.4, fontSize: 14, italic: true, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "Databento GLBX.MDP3 (MBP-10, MBO, trades); reports/report.md §2");
}

// ========== 4b. Pipeline: how the data is built ==========
{
  const s = content("setup", "Setup", "Data pipeline: from raw CME data to small tables",
    "Here's the pipeline. First, we list the Fed meetings, pick the exact contracts, and choose five normal days for each. Then we download five kinds of CME data from Databento, 12:30 to 3:30 only. Each file becomes minute and second tables, then gets deleted. 112 gigabytes of raw data shrink to 142 megabytes.");
  const steps = [
    ["Plan", "List Fed meetings, pick each contract, choose 5 normal days before each meeting"],
    ["Download", "Databento CME feed, 5 data types per day, 12:30–15:30 ET only"],
    ["Process", "Turn each raw file into minute and second tables, then delete it"],
    ["Check", "QA report: missing data, trading halts, feed delays, short normal-day lists"],
    ["Analyze", "Fed day vs. normal days, tests and all figures: one command, ~50 s"],
  ];
  const gap = 0.35, cw = (12.1 - 4 * gap) / 5;
  steps.forEach(([h, b], i) => {
    const x = 0.6 + i * (cw + gap);
    card(s, x, 1.9, cw, 2.75, "Step " + (i + 1));
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 2.1, w: 0.5, h: 0.5, fill: { color: i === 2 ? C.accent1 : C.accent6 }, line: { type: "none" }, objectName: "Step number " + (i + 1) });
    s.addText(String(i + 1), { x: x + 0.2, y: 2.1, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(h, { x: x + 0.2, y: 2.75, w: cw - 0.4, h: 0.4, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.2, y: 3.2, w: cw - 0.4, h: 1.35, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + cw + 0.06, y: 3.12, w: gap - 0.12, h: 0.3, fill: { color: C.accent5 }, line: { type: "none" }, objectName: "Flow arrow" });
  });
  // numbers: PLAN.md Open issue #35 (1,073 units, ~112 GB), README.md (features 142 MB), specs.md §1 (scratch cap 20 GB)
  const stats = [["1,073", "downloads", "one day × one data type, Jul 2022 – Sep 2026"], ["112 GB → 142 MB", "raw data → feature tables", "about 800× smaller; only the tables are kept"], ["≤ 20 GB", "disk used at any time", "raw files deleted right after processing"]];
  stats.forEach(([big, lab, sub], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.95, 3.8, 1.7, "Pipeline stat " + (i + 1));
    s.addText([{ text: big, options: { fontSize: 28, bold: true, color: C.accent1, breakLine: true } }, { text: lab, options: { fontSize: 15, bold: true, color: C.text1, breakLine: true } }, { text: sub, options: { fontSize: 13, color: C.accent6 } }],
      { x: x + 0.25, y: 5.05, w: 3.3, h: 1.5, valign: "middle", margin: 0, isTextBox: true });
  });
  source(s, "specs.md §1–7; PLAN.md (Open issue #35, run log); README.md; reports/data_inventory.md");
}

// ========== 4c. Pipeline: what we keep ==========
{
  const s = content("setup", "Setup", "What we keep: one row per contract per minute",
    "This is what we keep. From the top ten price levels: spreads, depth and data delays, per minute, and per second around 2 p.m. From every single order: adds and cancels, at and behind the best price. From trades: buy and sell volume. One command then rebuilds every result in under a minute.");
  s.addText("Raw data from Databento", { x: 0.6, y: 1.72, w: 3.5, h: 0.3, fontSize: 13, bold: true, color: C.accent6, margin: 0, isTextBox: true });
  s.addText("Table we keep", { x: 4.65, y: 1.72, w: 2.8, h: 0.3, fontSize: 13, bold: true, color: C.accent6, margin: 0, isTextBox: true });
  s.addText("What is in it", { x: 7.75, y: 1.72, w: 4.9, h: 0.3, fontSize: 13, bold: true, color: C.accent6, margin: 0, isTextBox: true });
  // definitions: specs.md §5.1–5.7; reports/data_inventory.md §3
  const rows = [
    ["MBP-10", "Top 10 price levels each side, every update", "mbp_minute\nmbp_second", "Spread, depth at 1 / 5 / 10 levels, mid price, feed delay (seconds only within ±5 min of 2:00)"],
    ["MBO", "Every single order: add, cancel, change, fill", "mbo_minute", "Adds and cancels at / behind the best price, flash orders"],
    ["Trades", "Every trade, with buyer or seller side", "trades_minute", "Buy and sell volume, net buying (OFI), number of trades"],
    ["Status + Definition", "Trading halts; tick size and contract details", "status_events\ndefinitions", "Halted minutes flagged and left out; prices converted to ticks"],
  ];
  rows.forEach(([raw, rawSub, tbl, what], i) => {
    const y = 2.1 + i * 1.0;
    card(s, 0.6, y, 3.6, 0.85, raw + " card");
    s.addText([{ text: raw, options: { bold: true, fontSize: 16, breakLine: true } }, { text: rawSub, options: { fontSize: 13, color: C.accent6 } }], { x: 0.8, y, w: 3.3, h: 0.85, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 4.27, y: y + 0.29, w: 0.3, h: 0.27, fill: { color: C.accent5 }, line: { type: "none" }, objectName: "Arrow" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.65, y, w: 2.8, h: 0.85, rectRadius: 0.08, fill: { color: C.text2 }, line: { type: "none" }, objectName: tbl + " chip" });
    s.addText(tbl, { x: 4.65, y, w: 2.8, h: 0.85, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(what, { x: 7.75, y, w: 4.95, h: 0.85, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText([{ text: "Every row is keyed by: ", options: { bold: true } }, { text: "date · Fed or normal day · meeting · contract · minute from 14:00 (−90 to +89) or second (−300 to +299)" }],
    { x: 0.6, y: 6.15, w: 12.1, h: 0.55, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  source(s, "specs.md §5; reports/data_inventory.md §3");
}

// ========== 5. Method ==========
{
  const s = content("setup", "Setup", "Method: compare each Fed day to normal days",
    "The method: for every minute on a Fed day, we compare the order book with the same minute on the five normal days before it. The gap is in log points. Read it like a percent that works for big drops: minus 100 means a third is left, minus 170 less than a fifth. Each meeting counts once, so n is 34.");
  // diagram
  for (let i = 0; i < 5; i++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * 0.95, y: 2.15, w: 0.8, h: 0.8, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.accent5, width: 1 }, objectName: "Normal day" });
    s.addText("Day " + (i + 1), { x: 0.6 + i * 0.95, y: 2.15, w: 0.8, h: 0.8, fontSize: 12, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  }
  s.addText("5 normal days before the meeting, same minute (e.g. 13:55)", { x: 0.6, y: 3.05, w: 4.6, h: 0.5, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.85, w: 4.6, h: 0.8, rectRadius: 0.08, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Fed day" });
  s.addText("Fed day, 13:55", { x: 0.6, y: 3.85, w: 4.6, h: 0.8, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 5.45, y: 3.05, w: 0.9, h: 0.6, fill: { color: C.accent6 }, line: { type: "none" }, objectName: "Arrow" });
  card(s, 6.6, 2.15, 2.7, 2.5, "Gap card");
  s.addText([{ text: "Gap", options: { bold: true, fontSize: 22, breakLine: true } }, { text: "log(Fed day) − log(normal avg), × 100 = \"log points\"", options: { fontSize: 14 } }],
    { x: 6.8, y: 2.3, w: 2.3, h: 2.2, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  // conversion table
  s.addText("How to read log points", { x: 9.7, y: 2.15, w: 3.0, h: 0.4, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true });
  const rows = [["Gap", "Depth left"], ["−25", "78%"], ["−50", "61%"], ["−100", "37%"], ["−170", "18%"]];
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, color: i === 0 ? C.accent6 : C.text1, fontSize: 15, align: "center", valign: "middle" } }))),
    { x: 9.7, y: 2.6, w: 3.0, colW: [1.5, 1.5], rowH: 0.4, border: { type: "solid", pt: 0.75, color: "E3E7ED" }, fill: { color: H.lt1 }, objectName: "Log point table" });
  bullets(s, ["Each meeting is one data point (n = 34). Error bands: resample whole meetings, 2,000 times.", "Main measure: contracts waiting at the best bid and ask (\"depth\"). Spreads barely move — they sit at 1 tick most of the time."], { x: 0.6, y: 5.05, w: 12.1, h: 1.3, fontSize: 15 });
  source(s, "reports/report.md §3");
}

// ========== 6. Auction trap ==========
{
  const s = content("setup", "Setup", "A trap: 1 p.m. Treasury auctions",
    "One trap: more than half of our normal days had a Treasury auction at 1 p.m., and no Fed day did. The orange line shows an auction thins the book for a few minutes. So we report every result twice, with all normal days and with auction-free days only. The main findings hold in both.");
  const w = 12.1, h = fitW(1680, 480, w);
  img(s, path.join(FIG, "auction_confound.png"), 0.6, 1.75, w, h, "Auction confound chart");
  card(s, 0.6, 5.4, 3.6, 1.3, "Stat 54");
  s.addText([{ text: "54%", options: { fontSize: 32, bold: true, color: C.accent1, breakLine: true } }, { text: "of normal days had a 1 p.m. auction; Fed days had none", options: { fontSize: 13, color: C.text1 } }],
    { x: 0.8, y: 5.45, w: 3.3, h: 1.2, valign: "middle", margin: 0, isTextBox: true });
  bullets(s, ["Every result shown two ways: all normal days (\"incl\", n = 34) and auction-free days only (\"excl\", n = 25).", "Outside 1 p.m. the two kinds of normal day look the same."], { x: 4.55, y: 5.5, w: 8.15, h: 1.2, fontSize: 15 });
  source(s, "reports/figures/analysis/auction_confound.png");
}

// ========== 7. Headline stats ==========
pres.addSection({ title: "Q1 Liquidity" });
{
  const s = content("q1", "Q1 Liquidity", "In the last 10 minutes, most of the book is gone",
    "Here's the size of it. In the ten minutes before 2 p.m., SOFR futures keep only about 18 percent of their normal depth at the best price. Fed funds futures keep about a third, Treasury futures 30 to 40 percent, and the S&P 500 E-mini about 56 percent. Nasdaq drops a little too, but too little for us to be confident.");
  const rows = [["SOFR futures", 18, "18%"], ["Fed funds futures", 35, "~35%"], ["Treasury futures", 35, "30–40%"], ["S&P 500 E-mini", 56, "56%"], ["Nasdaq E-mini *", 78, "78%"]];
  const bx = 3.6, bw = 7.4;
  s.addText("Depth at the best price, % of a normal day (13:50–13:59)", { x: 0.6, y: 1.8, w: 12, h: 0.4, fontSize: 15, color: C.accent6, margin: 0, isTextBox: true });
  rows.forEach(([lab, v, txt], i) => {
    const y = 2.4 + i * 0.82;
    s.addText(lab, { x: 0.6, y, w: 2.9, h: 0.55, fontSize: 18, bold: i < 4, color: i < 4 ? C.text1 : C.accent5, valign: "middle", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.05, w: bw, h: 0.45, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Normal bar" });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.05, w: bw * v / 100, h: 0.45, fill: { color: i < 4 ? C.accent1 : C.accent5 }, line: { type: "none" }, objectName: "Remaining bar" });
    s.addText(txt, { x: bx + bw + 0.2, y, w: 1.6, h: 0.55, fontSize: 24, bold: true, color: i < 4 ? C.accent1 : C.accent5, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("Grey = a normal day (100%).  * Nasdaq: only suggestive — the drop is about the size of our placebo error.", { x: 0.6, y: 6.5, w: 12.1, h: 0.35, fontSize: 12, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "reports/report.md §4.1; reports/tables/rq1_tests.md");
}

// ========== 8. Path ==========
{
  const s = content("q1", "Q1 Liquidity", "Best-price depth falls into 2:00 and dips again at 2:30",
    "This is best-price depth over the hour: contracts waiting at the best bid and ask, versus normal days. Zero means normal. Depth starts slipping about 20 minutes before 2 p.m. and falls hard in the last 10. It crashes at 2:00, recovers partway, then drops again at the 2:30 press conference. It never returns to normal within the hour.");
  const w = 12.1, h = fitW(1560, 365, w);
  img(s, path.join(IMG, "rq1_main_row1.png"), 0.6, 1.85, w, h, "Best-price depth path SR3_1 ZN ES");
  s.addText([
    { text: "Best-price depth = contracts waiting at the best bid + best ask (L1). Plotted: Fed day vs. normal days, log points (0 = normal).", options: { bold: true, color: C.text1, breakLine: true } },
    { text: "Minutes from 14:00   ·   dashed = statement   ·   dotted = press conference   ·   blue band = 95% range" },
  ], { x: 0.6, y: 1.85 + h + 0.05, w: 12.1, h: 0.55, fontSize: 12, color: C.accent6, align: "center", margin: 0, isTextBox: true });
  const ys = 1.85 + h + 0.8;
  [["SOFR (SR3_1)", "Bottom ≈ −360 at 14:00"], ["10-year Treasury (ZN)", "Bottom ≈ −300 at 14:00"], ["S&P 500 (ES)", "Bottom ≈ −210 at 14:00"]].forEach(([a, b], i) => {
    const x = 0.6 + i * 4.1;
    s.addText([{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { color: C.accent6 } }], { x, y: ys, w: 3.8, h: 0.75, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  source(s, "reports/figures/analysis/rq1_main.png (top row)");
}

// ========== 9. All 12 contracts ==========
{
  const s = content("q1", "Q1 Liquidity", "Best-price depth falls in all 12 contracts",
    "Every contract tells the same story. Each dot is the average fall in best-price depth over the last ten minutes, and the line is the 95 percent range. Blue uses all normal days, orange uses auction-free days. No range touches zero. The fall is biggest in short-term rate futures and smallest in stock index futures.");
  const h = 5.0, w = fitH(740, 720, h);
  img(s, path.join(IMG, "rq1_forest_T1.png"), 0.6, 1.75, w, h, "T1 withdrawal by contract");
  const x = 0.6 + w + 0.5, tw = 12.7 - x;
  s.addText([{ text: "−165 to −175", options: { fontSize: 30, bold: true, color: C.accent1, breakLine: true } }, { text: "SOFR futures (≈ 18% left)", options: { fontSize: 15, color: C.text1 } }], { x, y: 2.0, w: tw, h: 1.0, margin: 0, isTextBox: true });
  s.addText([{ text: "−94 to −121", options: { fontSize: 30, bold: true, color: C.accent1, breakLine: true } }, { text: "Treasury futures (30–40% left)", options: { fontSize: 15, color: C.text1 } }], { x, y: 3.2, w: tw, h: 1.0, margin: 0, isTextBox: true });
  s.addText([{ text: "−58", options: { fontSize: 30, bold: true, color: C.accent1, breakLine: true } }, { text: "S&P 500 E-mini (≈ 56% left)", options: { fontSize: 15, color: C.text1 } }], { x, y: 4.4, w: tw, h: 1.0, margin: 0, isTextBox: true });
  s.addText("Measure: best-price depth, last 10 min (13:50–13:59) vs. 13:00–13:29, Fed day minus normal days. 95% ranges never include 0.", { x, y: 5.65, w: tw, h: 0.8, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "reports/figures/analysis/rq1_forest.png (left); reports/tables/rq1_tests.md");
}

// ========== 10. Early ==========
{
  const s = content("q1", "Q1 Liquidity", "SOFR best-price depth is already low 30 min early",
    "Does depth fall even earlier? Between 30 and 11 minutes before 2 p.m., SOFR futures already have 20 to 45 log points less depth than normal. That's the one robust early signal. Treasuries and Nasdaq show nothing. The S&P looks slightly deeper, but that vanishes when we compare the same contract month.");
  const h = 5.0, w = fitH(772, 720, h);
  img(s, path.join(IMG, "rq1_forest_T2.png"), 0.6, 1.75, w, h, "T2 early withdrawal by contract");
  const x = 0.6 + w + 0.5, tw = 12.7 - x;
  const items = [[C.accent3, "SOFR (SR3)", "Depth 20–45 log points below normal from 13:30 to 13:49. Solid in every check."], [C.accent4, "Fed funds, 10-year", "Depth slightly lower, but weak evidence."], [C.accent5, "Other Treasuries, Nasdaq", "No early change."], [C.accent5, "S&P 500", "Depth looks higher — vanishes when we use the same contract month."]];
  items.forEach(([col, a, b], i) => {
    const y = 1.95 + i * 1.12;
    s.addShape(pres.shapes.OVAL, { x, y: y + 0.07, w: 0.26, h: 0.26, fill: { color: col }, line: { type: "none" }, objectName: "Status dot" });
    s.addText([{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { color: C.accent6 } }], { x: x + 0.45, y, w: tw - 0.45, h: 1.0, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  source(s, "reports/figures/analysis/rq1_forest.png (right); reports/report.md §4.2");
}

// ========== 11. Seconds ==========
{
  const s = content("q1", "Q1 Liquidity", "Best-price depth keeps falling in the last 10 seconds",
    "Zooming into seconds, best-price depth keeps falling right up to the bell. In the last ten seconds, it drops another 13 to 61 log points compared with the ten seconds before, in all 12 contracts. In the S&P, the bid-ask spread jumps by about three ticks right at 2:00:00, and is back to normal after about half a minute.");
  const w = 12.1, h = fitW(1560, 405, w);
  img(s, path.join(IMG, "rq1_seconds_row1.png"), 0.6, 1.8, w, h, "Second-level depth SR3_1 ZN ES");
  const ys = 1.8 + h + 0.4;
  card(s, 0.6, ys, 5.9, 1.25, "Seconds stat 1");
  s.addText([{ text: "−13 to −61", options: { fontSize: 28, bold: true, color: C.accent1, breakLine: true } }, { text: "extra fall in best-price depth, last 10 s vs. the 10 s before — all 12 contracts", options: { fontSize: 14, color: C.text1 } }], { x: 0.85, y: ys + 0.08, w: 5.5, h: 1.1, valign: "middle", margin: 0, isTextBox: true });
  card(s, 6.8, ys, 5.9, 1.25, "Seconds stat 2");
  s.addText([{ text: "+3 ticks", options: { fontSize: 28, bold: true, color: C.accent1, breakLine: true } }, { text: "S&P spread at 14:00:00–02; normal again after ~30 s", options: { fontSize: 14, color: C.text1 } }], { x: 7.05, y: ys + 0.08, w: 5.5, h: 1.1, valign: "middle", margin: 0, isTextBox: true });
  source(s, "reports/figures/analysis/rq1_seconds.png (top row); reports/tables/rq1_seconds_test.md");
}

// ========== 12. Recovery (native chart) ==========
{
  const s = content("q1", "Q1 Liquidity", "Recovery is slow — still under half by 3:30",
    "How fast does it come back? Slowly. At 2 p.m., SOFR and the 10-year keep only 3 to 5 percent of normal depth. Five minutes later, about 20 percent. Twenty to thirty minutes later, about 40 percent. Then the press conference knocks it back to about 20. By 3:30, it's still under half of a normal day.");
  const labels = ["14:00 low", "+5 min", "+20–30 min", "+40–50 min\n(press conf.)", "+80–89 min"];
  s.addChart(pres.charts.LINE, [
    { name: "SOFR (SR3_1)", labels, values: [3, 19, 34, 18, 44] },
    { name: "10-yr Treasury (ZN)", labels: labels.slice(0, 4), values: [5, 25, 40, 24] },
    { name: "S&P 500 (ES)", labels, values: [12, 26, 37, 26, 36] },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.75, w: 8.4, h: 4.9, objectName: "Recovery chart",
    chartColors: [H.accent1, H.accent2, H.dk1], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 9,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"",
    showLegend: true, legendPos: "b", showTitle: true, title: "Depth at best price, % of a normal day", titleFontSize: 14, titleColor: H.accent6,
  }));
  const x = 9.4, tw = 3.3;
  [["3–12%", "left at 14:00"], ["~20%", "after 5 minutes"], ["~40%", "after 20–30 minutes"], ["< 50%", "still at 15:30"]].forEach(([a, b], i) => {
    s.addText([{ text: a, options: { fontSize: 28, bold: true, color: C.accent1, breakLine: true } }, { text: b, options: { fontSize: 15, color: C.text1 } }], { x, y: 1.9 + i * 1.15, w: tw, h: 1.0, margin: 0, isTextBox: true });
  });
  s.addText("ZN is cut at +50 min (15:00 settlement).", { x, y: 6.4, w: tw, h: 0.4, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "reports/report.md §4.4; reports/tables/rq1_recovery.md");
}

// ========== 13. How it leaves ==========
{
  const s = content("q1", "Q1 Liquidity", "Rates cancel more; the S&P just gets fewer new orders",
    "Order-level data shows how depth disappears. In the last ten minutes, the 10-year sees about 5 times the normal cancels behind the best price; SOFR, 3.4 times. The S&P is different: cancels at the best price halve, so depth likely drops because fewer new orders arrive. And flash orders don't increase, so this isn't fast traders racing out.");
  s.addText("Cancels per minute, 13:50–13:59: Fed day ÷ average of normal days (1× = normal)", { x: 0.6, y: 1.72, w: 12.1, h: 0.35, fontSize: 15, color: C.accent6, margin: 0, isTextBox: true });
  // multiples = exp(log points / 100), from reports/tables/rq1_mbo_forms.md (incl): +167.5, +123.6, −73.6
  const cols = [["10-year Treasury (ZN)", "5.3×", "cancels behind the best price (+168 log points)", "Orders deeper in the book get pulled"],
    ["SOFR (SR3_1)", "3.4×", "cancels behind the best price (+124 log points)", "Orders deeper in the book get pulled"],
    ["S&P 500 (ES)", "0.5×", "cancels at the best price (−74 log points)", "Cancels fall, so depth likely drops from fewer new orders"]];
  cols.forEach(([h, big, what, take], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 2.2, 3.8, 3.05, h + " card");
    s.addText(h, { x: x + 0.3, y: 2.35, w: 3.2, h: 0.45, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(big, { x: x + 0.3, y: 2.8, w: 3.2, h: 0.85, fontSize: 48, bold: true, color: i < 2 ? C.accent1 : C.accent2, margin: 0, isTextBox: true });
    s.addText(what, { x: x + 0.3, y: 3.68, w: 3.2, h: 0.55, fontSize: 13, color: C.accent6, margin: 0, valign: "top", isTextBox: true });
    s.addText(take, { x: x + 0.3, y: 4.3, w: 3.2, h: 0.8, fontSize: 16, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.45, w: 12.1, h: 1.2, rectRadius: 0.08, fill: { color: C.text2 }, line: { type: "none" }, objectName: "Fleeting orders note" });
  s.addText([
    { text: "Flash orders = new orders cancelled or changed within 0.1 seconds of being placed.", options: { bold: true, breakLine: true } },
    { text: "Their share of all new orders does not rise: −8 percentage points in ES, −10 in SR3_1, +2 in ZN. So this does not look like fast traders racing out first." },
  ], { x: 0.9, y: 5.45, w: 11.5, h: 1.2, fontSize: 15, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
  source(s, "reports/report.md §4.5; reports/tables/rq1_mbo_forms.md (13:50–13:59, Fed day vs. normal days)");
}

// ========== 14. Price impact (native chart) ==========
{
  const s = content("q1", "Q1 Liquidity", "Right after 2:00, trading costs 2–3× more",
    "Thin books make trading expensive. Price impact is how far the price moves per 100 contracts of net buying. In the first five minutes after 2 p.m., it's 1.8 times normal in SOFR, 2 times in the S&P, and 3.4 times in the 10-year. It stays 40 to 90 percent higher until 2:30.");
  // ratios from reports/tables/rq1_lambda_windows.md: event [0,4] / control incl [0,4]
  const ratio = { SR3_1: 0.0778 / 0.0424, ES: 2.7045 / 1.2868, ZN: 0.1341 / 0.0393 };
  s.addChart(pres.charts.BAR, [{ name: "Price impact vs. normal day", labels: ["SOFR (SR3_1)", "S&P 500 (ES)", "10-yr Treasury (ZN)"], values: [ratio.SR3_1, ratio.ES, ratio.ZN].map((v) => Math.round(v * 10) / 10) }],
    Object.assign(chartBase(), {
      x: 0.6, y: 1.75, w: 7.6, h: 4.9, barDir: "col", objectName: "Price impact chart",
      chartColors: [H.accent1], showLegend: false, barGapWidthPct: 70,
      valAxisMinVal: 0, valAxisMaxVal: 4, valAxisMajorUnit: 1, valAxisLabelFormatCode: "0.0\"×\"",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"×\"", dataLabelColor: H.dk1, dataLabelFontSize: 16, dataLabelFontBold: true,
      showTitle: true, title: "Price impact, 14:00–14:04, × normal day (1.0× = same as normal)", titleFontSize: 14, titleColor: H.accent6,
    }));
  const x = 8.7, tw = 4.0;
  [["1.8–3.4×", "first 5 minutes after 2:00"], ["+40–90%", "still higher from 14:05 to 14:30"], ["≈ 1×", "before 2:00 — thinner book, but fewer trades"]].forEach(([a, b], i) => {
    s.addText([{ text: a, options: { fontSize: 28, bold: true, color: i < 2 ? C.accent1 : C.accent6, breakLine: true } }, { text: b, options: { fontSize: 15, color: C.text1 } }], { x, y: 2.0 + i * 1.4, w: tw, h: 1.2, margin: 0, isTextBox: true });
  });
  s.addText("Price impact = Kyle's λ: ticks moved per 100 contracts of net buying.", { x, y: 6.2, w: tw, h: 0.55, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "reports/tables/rq1_lambda_windows.md (Fed day vs. all normal days)");
}

// ========== 15. Latency (native chart) ==========
{
  const s = content("q1", "Q1 Liquidity", "The market data feed slows down too",
    "The market data itself also slows down. At 2 p.m., messages arrive about twice as slowly as normal for SOFR, and 1.5 to 1.9 times for Treasuries. One to three minutes later, it's 2 to 4 times. The S&P barely changes. So anything driven by live data reacts late.");
  const lab = ["SR3_0", "SR3_1", "SR3_2", "SR3_3", "ZT", "ZF", "ZN", "ZB", "ES", "NQ"];
  const val = [1.76, 2.19, 2.12, 2.01, 1.88, 1.46, 1.56, 1.54, 1.09, 0.97];
  s.addChart(pres.charts.BAR, [{ name: "Delay vs. normal day", labels: lab, values: val }],
    Object.assign(chartBase(), {
      x: 0.6, y: 1.75, w: 8.4, h: 4.9, barDir: "col", objectName: "Latency chart",
      chartColors: [H.accent2], showLegend: false, barGapWidthPct: 45,
      valAxisMinVal: 0, valAxisMaxVal: 2.5, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0\"×\"",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"×\"", dataLabelColor: H.dk1, dataLabelFontSize: 12,
      showTitle: true, title: "Feed delay at 14:00 (median), × normal day", titleFontSize: 14, titleColor: H.accent6,
    }));
  const x = 9.4, tw = 3.3;
  [["~2×", "SOFR futures at 14:00"], ["2–4×", "rate futures at 14:01–14:03"], ["1.09×", "S&P 500 — barely changes"]].forEach(([a, b], i) => {
    s.addText([{ text: a, options: { fontSize: 28, bold: true, color: C.accent2, breakLine: true } }, { text: b, options: { fontSize: 15, color: C.text1 } }], { x, y: 2.0 + i * 1.3, w: tw, h: 1.1, margin: 0, isTextBox: true });
  });
  s.addText("Delay = receive time − exchange time. Fed funds futures (ZQ) are lower on Fed days; cause unknown, not shown.", { x, y: 5.85, w: tw, h: 0.9, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true });
  source(s, "reports/tables/latency_t0.md; reports/figures/analysis/latency_med.png");
}

// ========== 16. Q2 scatter ==========
pres.addSection({ title: "Q2 Leak" });
{
  const s = content("q2", "Q2 Leak", "Order flow before 2:00 does not predict the surprise",
    "Question two: is there a leak? pc1 measures the surprise: how much short-term rate futures moved from 1:59 to 2:19. Positive is hawkish, negative is dovish. If informed traders bought before dovish news, the dots would slope down. They do, but weakly: correlation minus 0.18, p equals 0.28. Not significant, and the same for all three order-flow signals.");
  const h = 4.6, w = fitH(540, 420, h);
  img(s, path.join(IMG, "rq2_scatter_tl.png"), 0.6, 1.8, w, h, "ES trade OFI vs surprise scatter");
  const x = 0.6 + w + 0.45, tw = 12.7 - x;
  s.addText([{ text: "r = −0.18", options: { fontSize: 34, bold: true, color: C.accent2, breakLine: true } }, { text: "p = 0.28  ·  n = 34 meetings  ·  not significant", options: { fontSize: 15, color: C.text1 } }], { x, y: 1.75, w: tw, h: 1.0, margin: 0, isTextBox: true });
  // pc1 definition: reports/analysis_phase2.md §2 and §6.1; loadings in reports/tables/surprise_pc1_loadings.md
  card(s, x, 2.9, tw, 2.25, "pc1 definition card");
  s.addText([
    { text: "y-axis: pc1_post = the Fed surprise in one number", options: { bold: true, fontSize: 15, breakLine: true } },
    { text: "How much short-term rate futures moved from 13:59 to 14:19.", options: { bullet: { indent: 14 }, breakLine: true } },
    { text: "Combines Fed funds (mp1) and 4 SOFR contracts into their first principal component; SOFR carries most of the weight (≈ 0.5 each vs. 0.06).", options: { bullet: { indent: 14 }, breakLine: true } },
    { text: "> 0 = hawkish (rates up), < 0 = dovish. Unit: standard deviations.", options: { bullet: { indent: 14 }, breakLine: true } },
    { text: "Starts at 13:59, so it does not overlap the order-flow window.", options: { bullet: { indent: 14 } } },
  ], { x: x + 0.2, y: 2.98, w: tw - 0.4, h: 2.1, fontSize: 14, color: C.text1, paraSpaceAfter: 4, valign: "top", margin: 0, isTextBox: true });
  bullets(s, [
    "x-axis: net buying in S&P futures, 13:40–14:00 = (buy − sell volume) ÷ total volume.",
    "Expected slope: negative (buying before dovish news). Same result for all 3 order-flow signals.",
  ], { x, y: 5.4, w: tw, h: 1.3, fontSize: 14, paraSpaceAfter: 4 });
  source(s, "reports/figures/analysis/rq2_scatter.png (top left); reports/tables/rq2_tests.md, surprise_pc1_loadings.md; reports/analysis_phase2.md");
}

// ========== 17. Drift ==========
{
  const s = content("q2", "Q2 Leak", "Prices don't drift toward the news ahead of time",
    "Does the price drift toward the news early? We split meetings into hawkish and dovish. Before 2 p.m., the two lines sit on top of each other; they split only after the statement. So the market shows no sign of knowing the direction. The S&P does rise about 5 basis points more than usual from 1:30, but that's borderline.");
  const h = 4.9, w = fitH(600, 366, h);
  img(s, path.join(IMG, "rq2_drift_es.png"), 0.6, 1.75, w, h, "ES drift by surprise sign");
  const x = 0.6 + w + 0.5, tw = 12.7 - x;
  s.addText([{ text: "+0.4 bp", options: { fontSize: 32, bold: true, color: C.accent2, breakLine: true } }, { text: "gap between hawkish and dovish days before 2:00 (range −6.9 to +8.1)", options: { fontSize: 15, color: C.text1 } }], { x, y: 1.95, w: tw, h: 1.6, margin: 0, isTextBox: true });
  s.addText([{ text: "+4.8 bp", options: { fontSize: 32, bold: true, color: C.accent4, breakLine: true } }, { text: "S&P rise vs. normal days, 13:30–14:00 — borderline (range −0.3 to +10.4)", options: { fontSize: 15, color: C.text1 } }], { x, y: 3.85, w: tw, h: 1.6, margin: 0, isTextBox: true });
  source(s, "reports/figures/analysis/rq2_drift.png (top left); reports/tables/rq2_drift.md");
}

// ========== 18. Power ==========
{
  const s = content("q2", "Q2 Leak", "\"Not found\" is not the same as \"no leak\"",
    "But 'not found' isn't 'no leak'. Earlier research found leaks around big surprises, 12.5 basis points or more. Our biggest surprise was under 12; the median was 0.3. With 34 meetings, we can only reliably detect a correlation of about 0.47. At the earlier study's effect size, we'd catch it less than half the time.");
  const w = 10.0, h = fitW(1440, 504, w);
  img(s, path.join(FIG, "mp1_timeseries.png"), (13.333 - w) / 2, 1.7, w, h, "Policy surprise per meeting");
  const ys = 1.7 + h + 0.2;
  const st = [["0", "big surprises (≥ 12.5 bp, as in Bernile–Hu–Tang 2016)"], ["0.3 bp", "median surprise; largest 11.9 bp"], ["0.47", "smallest correlation we can reliably detect (n = 34)"], ["~47%", "chance to detect the earlier study's effect, spread over all meetings"]];
  st.forEach(([a, b], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, ys, 2.82, 1.45, "Power stat " + i);
    s.addText([{ text: a, options: { fontSize: 28, bold: true, color: C.accent2, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: C.text1 } }], { x: x + 0.2, y: ys + 0.08, w: 2.45, h: 1.3, valign: "top", margin: 0, isTextBox: true });
  });
  source(s, "reports/figures/analysis/mp1_timeseries.png; reports/tables/rq2_power.md, rq2_power_bht.md");
}

// ========== 19. Robustness ==========
pres.addSection({ title: "Wrap-up" });
{
  const s = content("wrap", "Wrap-up", "The liquidity drop survives every check",
    "Are the liquidity results fragile? We changed one setting at a time, nine ways, and ran a placebo: treat a normal day as a Fed day. The real drops stay far from zero every time; the placebo sits near zero, off by at most 25 log points. Nasdaq's drop is about that size, so we only call it suggestive.");
  // reports/tables/robust_long.csv: setting=main vs placebo_rank1, T1, incl
  const labs = ["ZQ0", "ZQ1", "SR3_0", "SR3_1", "SR3_2", "SR3_3", "ZT", "ZF", "ZN", "ZB", "ES", "NQ"];
  const real = [-97.9, -99.1, -168.3, -173.7, -174.7, -165.6, -120.8, -104.8, -94.3, -97.2, -57.5, -24.9];
  const plac = [2.1, 3.1, 3.6, 10.9, 4.1, 2.3, 0.9, 4.3, 8.0, 5.8, 5.6, 2.3];
  s.addChart(pres.charts.BAR, [{ name: "Real Fed day", labels: labs, values: real }, { name: "Placebo (a normal day as fake Fed day)", labels: labs, values: plac }],
    Object.assign(chartBase(), {
      x: 0.6, y: 1.75, w: 6.6, h: 4.95, barDir: "col", objectName: "Real vs placebo chart",
      chartColors: [H.accent1, H.accent5], barGapWidthPct: 40, barOverlapPct: 0,
      valAxisMinVal: -200, valAxisMaxVal: 25, valAxisMajorUnit: 50, catAxisLabelPos: "low", catAxisLabelFontSize: 11,
      showLegend: true, legendPos: "b",
      showTitle: true, title: "Last-10-minute drop, log points (all normal days)", titleFontSize: 14, titleColor: H.accent6,
    }));
  const w = 6.6;
  const x = 0.6 + w + 0.6, tw = 12.7 - x;
  s.addText([{ text: "9 settings × 2 versions × 12 contracts", options: { fontSize: 22, bold: true, color: C.text1, breakLine: true } }, { text: "The 10-minute drop is significant in every single case; estimates move by less than 10 log points.", options: { fontSize: 15, color: C.text1 } }], { x, y: 1.95, w: tw, h: 1.3, margin: 0, isTextBox: true });
  s.addText("Settings changed one at a time", { x, y: 3.45, w: tw, h: 0.35, fontSize: 14, bold: true, color: C.accent6, margin: 0, isTextBox: true });
  s.addText("3 normal days instead of 5 · plain differences · earlier baseline · drop halted minutes · drop slow-feed minutes · keep 1 p.m. minutes · keep post-15:00 Treasury minutes · same contract month · placebo", { x, y: 3.8, w: tw, h: 1.3, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  card(s, x, 5.25, tw, 1.45, "Placebo card");
  s.addText([{ text: "Placebo error ≤ 25  vs.  real drop 54–175", options: { bold: true, fontSize: 17, color: C.text1, breakLine: true } }, { text: "Nasdaq (−25) is the same size as the error, so it is only \"suggestive\".", options: { fontSize: 14, color: C.accent6 } }], { x: x + 0.25, y: 5.3, w: tw - 0.5, h: 1.35, valign: "middle", margin: 0, isTextBox: true });
  source(s, "reports/tables/robust_long.csv (main vs. placebo_rank1, incl); reports/report.md §6");
}

// ========== 20. Scorecard ==========
{
  const s = content("wrap", "Wrap-up", "Scorecard: what we can and can't say",
    "The scorecard. Solid: the big drop in rate futures and the S&P, SOFR thinning 30 minutes early, pulling to the last seconds, slow recovery, and higher costs after 2 p.m. Suggestive: the Nasdaq drop, early thinning in Fed funds and the 10-year, and a small pre-Fed S&P rise. Not supported: order flow predicting the surprise.");
  const cols = [
    ["Solid", C.accent3, ["Big drop before 2:00 in rate futures and S&P", "SOFR thins 30 min early", "Pulling lasts into the final 10 seconds", "Slow recovery; not back by 15:30", "Price impact 1.8–3.4× right after 2:00", "Second dip at the 2:30 press conference"]],
    ["Suggestive", C.accent4, ["Nasdaq drop (≈ −25)", "Early thinning in Fed funds and 10-year", "S&P +4.8 bp pre-Fed rise"]],
    ["Not supported", C.accent5, ["Order flow before 2:00 predicts the surprise or the price move", "S&P book thickens early"]],
  ];
  cols.forEach(([h, col, items], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.85, 3.8, 4.85, h + " column");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.3, y: 2.1, w: 2.1, h: 0.45, rectRadius: 0.22, fill: { color: col }, line: { type: "none" }, objectName: h + " chip" });
    s.addText(h, { x: x + 0.3, y: 2.1, w: 2.1, h: 0.45, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    bullets(s, items, { x: x + 0.3, y: 2.8, w: 3.25, h: 3.7, fontSize: 15 });
  });
  source(s, "reports/report.md §7");
}

// ========== 21. Practical ==========
{
  const s = content("wrap", "Wrap-up", "What this means if you trade around the Fed",
    "In practice: finish large orders before 1:30. If you must trade after 2, wait at least 20 minutes and avoid the 2:30 press conference. Even then, plan for about 40 percent of normal depth, and expect the first five minutes to cost two to three times more. And don't use 1 p.m. auction days as your normal benchmark.");
  const cols = [
    ["1", "Before 2:00", ["Finish large orders before 13:30 — SOFR is already thin by then.", "In the last 10 minutes only 18–56% of normal depth is left."]],
    ["2", "After 2:00", ["Wait at least 20 minutes; skip 14:30–14:40.", "Size orders for ~40% of normal depth.", "First 5 minutes: price impact 1.8–3.4× normal."]],
    ["3", "Systems and data", ["Rate futures data runs 2–4× slower at 14:01–14:03.", "Don't use 1 p.m. auction days as a \"normal\" benchmark."]],
  ];
  cols.forEach(([num, h, items], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.85, 3.8, 4.85, h + " card");
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 2.1, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Number " + num });
    s.addText(num, { x: x + 0.3, y: 2.1, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(h, { x: x + 1.05, y: 2.1, w: 2.6, h: 0.6, fontSize: 19, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    bullets(s, items, { x: x + 0.3, y: 2.95, w: 3.25, h: 3.6, fontSize: 17 });
  });
  source(s, "reports/report.md §8");
}

// ========== 22. Limits & next ==========
{
  const s = content("wrap", "Wrap-up", "Limits and next steps",
    "Some limits. We have 34 meetings, all since 2022, because data access was cut off. More than half our normal days had auctions. And our depth leaves out implied quotes, so real SOFR depth may be higher. Next, once access returns, we'll rebuild clean comparison days and grow the sample to about 60 meetings.");
  const cols = [["Limits", C.accent5, ["Only 34 meetings, all since 2022 (data access cut off).", "54% of normal days had a 1 p.m. auction; auction-free set has 25 meetings.", "No big surprises in the sample, so the leak test is weak.", "Depth excludes implied (spread-generated) quotes."]],
    ["Next steps", C.accent3, ["Rebuild normal days with no auctions: 5 clean days per meeting.", "Add 2018–2019 and early 2022: about 60 meetings.", "Check implied quotes for SOFR and 10-year (CMBP-1 data).", "Finer data: 100 ms bars, hidden (iceberg) orders."]]];
  cols.forEach(([h, col, items], i) => {
    const x = 0.6 + i * 6.25;
    card(s, x, 1.85, 5.85, 4.85, h + " card");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.35, y: 2.1, w: 1.9, h: 0.45, rectRadius: 0.22, fill: { color: col }, line: { type: "none" }, objectName: h + " chip" });
    s.addText(h, { x: x + 0.35, y: 2.1, w: 1.9, h: 0.45, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    bullets(s, items, { x: x + 0.35, y: 2.85, w: 5.15, h: 3.7, fontSize: 18 });
  });
  source(s, "reports/report.md §9–10");
}

// ========== 23. Closing ==========
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Wrap-up" });
  s.addText("Three things to remember", { x: 0.8, y: 0.8, w: 11.7, h: 0.9, fontSize: 40, bold: true, color: C.background1, margin: 0, isTextBox: true });
  const items = [["18–56%", "of normal depth is left at the best price in the 10 minutes before a Fed statement."], ["< 50%", "still by 3:30 p.m. — liquidity comes back slowly, with a second dip at the press conference."], ["No leak found", "— but with 34 meetings and no big surprises, only large effects could be detected."]];
  items.forEach(([a, b], i) => {
    const y = 2.1 + i * 1.5;
    s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.1, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Number " + (i + 1) });
    s.addText(String(i + 1), { x: 0.8, y: y + 0.1, w: 0.7, h: 0.7, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText([{ text: a + "  ", options: { bold: true, color: "F2A27F" } }, { text: b, options: { color: C.background1 } }], { x: 1.8, y, w: 10.7, h: 0.9, fontSize: 22, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("Thank you — questions?", { x: 0.8, y: 6.5, w: 11.7, h: 0.5, fontSize: 18, color: "CADCF5", margin: 0, isTextBox: true });
  s.addNotes("Three things to remember. One: before a Fed statement, the best-price queue shrinks to between a fifth and a half of normal. Two: it comes back slowly, still under half by 3:30. Three: we see no early trading on the news, but our test is only strong enough for large effects. Thanks, happy to take questions.");
  n++;
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", n);
})();
