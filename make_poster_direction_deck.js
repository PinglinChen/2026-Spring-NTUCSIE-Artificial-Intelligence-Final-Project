const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = __dirname;
const OUT = path.join(ROOT, "LINEGO_Workshop_Poster_Direction.pptx");

const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE";
pptx.author = "LINEGO DRL Dispatch Team";
pptx.subject = "Workshop poster direction";
pptx.title = "LINEGO Workshop Poster Direction";
pptx.company = "NTU AI Final Project";
pptx.lang = "zh-TW";
pptx.theme = {
  headFontFace: "Aptos Display",
  bodyFontFace: "Aptos",
  lang: "zh-TW",
};
pptx.defineLayout({ name: "A0LAND", width: 13.333, height: 7.5 });
pptx.layout = "A0LAND";
pptx.margin = 0;

const C = {
  ink: "18212F",
  mute: "6B7280",
  pale: "F6F4EF",
  panel: "FFFFFF",
  teal: "0F766E",
  teal2: "14B8A6",
  blue: "2563EB",
  red: "E11D48",
  amber: "D97706",
  line: "D6D3CB",
};

function exists(p) {
  return fs.existsSync(p);
}

function addTitle(slide, title, subtitle) {
  slide.addText(title, {
    x: 0.55, y: 0.38, w: 8.7, h: 0.38,
    fontFace: "Aptos Display", fontSize: 22, bold: true, color: C.ink,
    margin: 0,
  });
  if (subtitle) {
    slide.addText(subtitle, {
      x: 0.57, y: 0.81, w: 8.9, h: 0.26,
      fontSize: 9.5, color: C.mute, margin: 0,
    });
  }
  slide.addShape(pptx.ShapeType.line, {
    x: 0.55, y: 1.15, w: 12.25, h: 0,
    line: { color: C.line, width: 0.7 },
  });
}

function pill(slide, text, x, y, w, color = C.teal) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h: 0.3,
    rectRadius: 0.04,
    fill: { color },
    line: { color },
  });
  slide.addText(text, {
    x: x + 0.08, y: y + 0.07, w: w - 0.16, h: 0.16,
    fontSize: 7.5, bold: true, color: "FFFFFF", align: "center", margin: 0,
  });
}

function note(slide, text, x, y, w, h, color = C.panel) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h,
    rectRadius: 0.06,
    fill: { color },
    line: { color: C.line, width: 0.8 },
  });
  slide.addText(text, {
    x: x + 0.16, y: y + 0.13, w: w - 0.32, h: h - 0.22,
    fontSize: 9.2, color: C.ink, fit: "shrink", breakLine: false,
    valign: "top", margin: 0,
  });
}

function addImageOrPlaceholder(slide, img, x, y, w, h, label) {
  if (exists(img)) {
    slide.addImage({ path: img, x, y, w, h });
  } else {
    slide.addShape(pptx.ShapeType.rect, {
      x, y, w, h,
      fill: { color: "F3F4F6" },
      line: { color: C.line, width: 0.8, dash: "dash" },
    });
    slide.addText(label, {
      x: x + 0.18, y: y + h / 2 - 0.12, w: w - 0.36, h: 0.24,
      fontSize: 9, color: C.mute, align: "center", margin: 0,
    });
  }
}

function slideBase(bg = C.pale) {
  const slide = pptx.addSlide();
  slide.background = { color: bg };
  return slide;
}

const imgs = {
  pred: path.join(ROOT, "linego_group1_demand_prediction/outputs/regression/plots/prediction_sample_plot.png"),
  feat: path.join(ROOT, "linego_group1_demand_prediction/outputs/regression/plots/feature_importance_plot.png"),
  agg: path.join(ROOT, "linego_group1_demand_prediction/outputs/tweedie/plots/aggregate_prediction_plot.png"),
  train: path.join(ROOT, "models/training_metrics.png"),
};

// 1
{
  const s = slideBase("F4F0E8");
  s.addText("LINEGO 智慧車隊派遣與公平性優化系統", {
    x: 0.55, y: 0.72, w: 9.4, h: 0.55,
    fontSize: 27, bold: true, color: C.ink, margin: 0,
  });
  s.addText("Workshop A0 Poster Direction Draft", {
    x: 0.58, y: 1.34, w: 4.3, h: 0.25,
    fontSize: 10, color: C.teal, bold: true, margin: 0,
  });
  s.addText("需求預測 D_hat + Gymnasium 派遣模擬器 + DQN 策略，展示效率、等待時間與司機收益公平性的取捨。", {
    x: 0.58, y: 1.85, w: 6.6, h: 0.65,
    fontSize: 15, color: C.ink, margin: 0, fit: "shrink",
  });
  ["需求預測", "模擬環境", "DRL 派遣", "Workshop Demo"].forEach((t, i) => pill(s, t, 0.58 + i * 1.25, 2.75, 1.02, [C.teal, C.blue, C.red, C.amber][i]));
  s.addShape(pptx.ShapeType.rect, { x: 8.2, y: 0, w: 5.13, h: 7.5, fill: { color: C.ink }, line: { color: C.ink } });
  s.addText("Poster goal", { x: 8.65, y: 0.75, w: 2.2, h: 0.28, fontSize: 12, bold: true, color: "FFFFFF", margin: 0 });
  s.addText("30 秒看懂系統\n2 分鐘看懂技術\n5 分鐘看懂結果", {
    x: 8.65, y: 1.22, w: 3.7, h: 1.35, fontSize: 24, bold: true, color: "FFFFFF", breakLine: false, margin: 0,
  });
  note(s, "這份 PPTX 是海報方向稿：每張 slide 對應 A0 海報上的一個區塊或展示素材。", 8.65, 5.55, 3.85, 0.95, "232B3A");
}

// 2
{
  const s = slideBase();
  addTitle(s, "A0 海報故事線", "從真實資料出發，把派遣問題轉成可訓練、可比較、可展示的系統。");
  const nodes = [
    ["LINEGO logs", "trip_driver_log parquet\n司機、訂單、ETA、距離"],
    ["D_hat", "組一需求預測\n下一個 time slot demand"],
    ["TaxiDispatchEnv", "組二 Gymnasium 環境\nstate / action / reward"],
    ["DQN Agent", "組三 DRL policy\n學習派遣決策"],
    ["KPI", "完成率、等待、取消\n收益與 Gini"],
  ];
  nodes.forEach((n, i) => {
    const x = 0.65 + i * 2.48;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 2.15, w: 1.8, h: 1.05, rectRadius: 0.06, fill: { color: "FFFFFF" }, line: { color: C.line } });
    s.addText(n[0], { x: x + 0.13, y: 2.32, w: 1.54, h: 0.22, fontSize: 11, bold: true, color: C.ink, margin: 0 });
    s.addText(n[1], { x: x + 0.13, y: 2.68, w: 1.54, h: 0.38, fontSize: 7.5, color: C.mute, fit: "shrink", margin: 0 });
    if (i < nodes.length - 1) {
      s.addShape(pptx.ShapeType.line, { x: x + 1.88, y: 2.68, w: 0.5, h: 0, line: { color: C.teal, width: 1.4, beginArrowType: "none", endArrowType: "triangle" } });
    }
  });
  note(s, "海報主訊息：我們不是只做一個模型，而是把資料、預測、模擬與決策接成完整閉環。", 0.75, 4.65, 5.5, 0.75);
  note(s, "現場講法：先講 pipeline，再用前端展示同 seed 下不同策略的 KPI 差異。", 6.75, 4.65, 5.5, 0.75);
}

// 3
{
  const s = slideBase();
  addTitle(s, "A0 版面草圖", "建議採三欄式，左資料、中環境、右 DRL 結果。");
  const cols = [
    ["左欄：問題與資料", "問題背景\n資料來源\nD_hat 預測圖\nFeature importance"],
    ["中欄：模擬環境", "TaxiDispatchEnv\n司機 FSM\n15 維 state\nTop-K action\nReward 設計"],
    ["右欄：DRL 與結果", "DQN 架構\ntraining curve\nbaseline table\nfront-end 戰情室截圖"],
  ];
  cols.forEach((c, i) => {
    const x = 0.55 + i * 4.16;
    s.addShape(pptx.ShapeType.rect, { x, y: 1.55, w: 3.72, h: 4.85, fill: { color: "FFFFFF" }, line: { color: [C.teal, C.blue, C.red][i], width: 1.2 } });
    s.addText(c[0], { x: x + 0.2, y: 1.8, w: 3.2, h: 0.28, fontSize: 13, bold: true, color: [C.teal, C.blue, C.red][i], margin: 0 });
    s.addText(c[1], { x: x + 0.2, y: 2.4, w: 3.25, h: 2.0, fontSize: 13.5, color: C.ink, breakLine: false, margin: 0, fit: "shrink" });
    s.addShape(pptx.ShapeType.rect, { x: x + 0.2, y: 4.75, w: 3.25, h: 1.15, fill: { color: "F8FAFC" }, line: { color: C.line, dash: "dash" } });
    s.addText("放主要圖表 / 截圖", { x: x + 0.2, y: 5.2, w: 3.25, h: 0.2, fontSize: 8.5, color: C.mute, align: "center", margin: 0 });
  });
}

// 4
{
  const s = slideBase();
  addTitle(s, "系統架構圖", "這張適合放在海報中上方，讓路過的人先看懂三組怎麼接起來。");
  const items = [
    ["組一", "Demand Predictor", "輸出 D_hat"],
    ["組二", "TaxiDispatchEnv", "回傳 obs / reward / info"],
    ["組三", "DQN Agent", "輸出 action"],
  ];
  items.forEach((it, i) => {
    const x = 1.0 + i * 4.0;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 2.05, w: 2.55, h: 1.75, rectRadius: 0.07, fill: { color: "FFFFFF" }, line: { color: [C.teal, C.blue, C.red][i], width: 1.2 } });
    pill(s, it[0], x + 0.22, 2.28, 0.72, [C.teal, C.blue, C.red][i]);
    s.addText(it[1], { x: x + 0.22, y: 2.78, w: 2.1, h: 0.28, fontSize: 14, bold: true, color: C.ink, margin: 0 });
    s.addText(it[2], { x: x + 0.22, y: 3.22, w: 2.0, h: 0.25, fontSize: 9, color: C.mute, margin: 0 });
    if (i < 2) s.addShape(pptx.ShapeType.line, { x: x + 2.72, y: 2.95, w: 1.1, h: 0, line: { color: C.ink, width: 1.3, endArrowType: "triangle" } });
  });
  note(s, "要強調：組二不是前端而已，組二是把現實派遣抽象成 DRL 可訓練的 environment。", 1.1, 5.15, 10.8, 0.65);
}

// 5
{
  const s = slideBase();
  addTitle(s, "組一：需求預測區塊", "海報左欄建議放一張預測曲線與一張 feature importance。");
  addImageOrPlaceholder(s, imgs.pred, 0.7, 1.55, 5.8, 3.15, "prediction_sample_plot.png");
  addImageOrPlaceholder(s, imgs.feat, 7.0, 1.55, 5.3, 3.15, "feature_importance_plot.png");
  note(s, "一句話：D_hat 是下一個 15 分鐘的預測需求，提供 DRL 對未來供需壓力的前瞻訊號。", 0.8, 5.35, 5.55, 0.7);
  note(s, "右圖不是 DRL 權重，而是組一需求模型判斷哪些特徵對預測最重要。", 7.0, 5.35, 5.25, 0.7);
}

// 6
{
  const s = slideBase();
  addTitle(s, "組二：模擬環境區塊", "海報中欄放 state/action/reward，讓組二技術工作被清楚看見。");
  note(s, "State：15 維正規化 observation\n供給、需求壓力、等待、完成、取消、公平性、疲勞、接單率、D_hat、距離與空間密度。", 0.75, 1.55, 3.7, 1.4);
  note(s, "Action：Discrete(top_k + 1)\n0 表示不派單或探索，1..K 表示選 Top-K 候選司機。", 4.85, 1.55, 3.35, 1.4);
  note(s, "Reward：效率 + 公平\n完成與收益給正向，等待、取消、Gini 與失敗 action 給懲罰。", 8.6, 1.55, 3.45, 1.4);
  const steps = ["IDLE", "TO_PICKUP", "ON_TRIP", "IDLE / RESTING"];
  steps.forEach((t, i) => {
    const x = 1.0 + i * 2.8;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 4.05, w: 1.7, h: 0.65, rectRadius: 0.07, fill: { color: i === 0 ? C.teal : i === 1 ? C.blue : i === 2 ? C.red : C.amber }, line: { color: "FFFFFF" } });
    s.addText(t, { x, y: 4.27, w: 1.7, h: 0.18, fontSize: 9, bold: true, color: "FFFFFF", align: "center", margin: 0 });
    if (i < steps.length - 1) s.addShape(pptx.ShapeType.line, { x: x + 1.82, y: 4.38, w: 0.78, h: 0, line: { color: C.ink, width: 1.2, endArrowType: "triangle" } });
  });
  s.addText("司機有限狀態機（FSM）", { x: 1.0, y: 3.55, w: 3.5, h: 0.25, fontSize: 12, bold: true, color: C.ink, margin: 0 });
}

// 7
{
  const s = slideBase();
  addTitle(s, "組三：DRL 結果區塊", "海報右欄放 DQN 訓練曲線與策略比較。");
  addImageOrPlaceholder(s, imgs.train, 0.75, 1.45, 6.1, 3.4, "models/training_metrics.png");
  s.addText("Baseline comparison table", { x: 7.4, y: 1.55, w: 3.8, h: 0.25, fontSize: 13, bold: true, color: C.ink, margin: 0 });
  const rows = [
    ["Policy", "Completed", "Wait", "Gini"],
    ["nearest", "高", "中", "偏高"],
    ["fair", "中高", "中", "較低"],
    ["random", "不穩", "高", "不穩"],
    ["DQN", "待比較", "待比較", "待比較"],
  ];
  rows.forEach((r, i) => {
    const y = 2.05 + i * 0.42;
    r.forEach((v, j) => {
      s.addShape(pptx.ShapeType.rect, { x: 7.4 + j * 1.1, y, w: 1.08, h: 0.38, fill: { color: i === 0 ? C.ink : "FFFFFF" }, line: { color: C.line } });
      s.addText(v, { x: 7.43 + j * 1.1, y: y + 0.11, w: 1.02, h: 0.12, fontSize: 7.5, color: i === 0 ? "FFFFFF" : C.ink, bold: i === 0, align: "center", margin: 0 });
    });
  });
  note(s, "海報上表格請換成實際跑出的數值：completed、cancelled、avg_wait、income_gini、revenue、total_reward。", 7.4, 4.65, 4.45, 0.75);
}

// 8
{
  const s = slideBase();
  addTitle(s, "Workshop 現場 Demo 動線", "建議固定 seed，避免現場結果每次跳動太大。");
  const flow = [
    "打開 streamlit_all.py",
    "固定 seed / steps",
    "切 nearest / fair / DQN",
    "看 KPI 與地圖",
    "收尾講 Gini 公平性",
  ];
  flow.forEach((t, i) => {
    const y = 1.55 + i * 0.82;
    s.addShape(pptx.ShapeType.ellipse, { x: 0.85, y, w: 0.42, h: 0.42, fill: { color: C.teal }, line: { color: C.teal } });
    s.addText(String(i + 1), { x: 0.85, y: y + 0.13, w: 0.42, h: 0.12, fontSize: 8, bold: true, color: "FFFFFF", align: "center", margin: 0 });
    s.addText(t, { x: 1.45, y: y + 0.08, w: 4.5, h: 0.2, fontSize: 13, bold: true, color: C.ink, margin: 0 });
  });
  note(s, "現場一句話：我們展示的不只是模型分數，而是策略在派遣市場裡造成的效率與公平性差異。", 7.2, 1.65, 4.9, 0.85);
  note(s, "工具建議：海報排版用 Canva / Figma；資料圖用 repo 內 PNG；現場 demo 用 Streamlit。", 7.2, 3.05, 4.9, 0.85);
}

// 9
{
  const s = slideBase();
  addTitle(s, "海報製作時程", "6/9 23:59 前要上傳給助教代印，建議倒推。");
  const tasks = [
    ["6/6", "各組交圖表與一句話結論"],
    ["6/7", "完成 A0 第一版"],
    ["6/8", "全組用海報 dry run"],
    ["6/9 白天", "修文字、統一圖表、輸出 PDF"],
    ["6/9 23:59", "上傳 NTU Cool"],
  ];
  tasks.forEach((t, i) => {
    const x = 0.9 + i * 2.35;
    s.addShape(pptx.ShapeType.line, { x: 1.1, y: 3.35, w: 10.1, h: 0, line: { color: C.line, width: 2 } });
    s.addShape(pptx.ShapeType.ellipse, { x, y: 3.1, w: 0.55, h: 0.55, fill: { color: [C.teal, C.blue, C.red, C.amber, C.ink][i] }, line: { color: "FFFFFF" } });
    s.addText(t[0], { x: x - 0.25, y: 2.45, w: 1.1, h: 0.22, fontSize: 11, bold: true, color: C.ink, align: "center", margin: 0 });
    s.addText(t[1], { x: x - 0.45, y: 3.95, w: 1.45, h: 0.55, fontSize: 8.5, color: C.ink, align: "center", fit: "shrink", margin: 0 });
  });
  note(s, "最晚 6/8 就要完成可講版本；6/9 只做修圖與輸出，不再大改故事線。", 2.2, 5.5, 8.7, 0.55);
}

// 10
{
  const s = slideBase(C.ink);
  s.addText("推薦工具與交付物", { x: 0.6, y: 0.55, w: 4.5, h: 0.35, fontSize: 22, bold: true, color: "FFFFFF", margin: 0 });
  const tools = [
    ["Figma", "多人協作排 A0，適合控制版面與元件"],
    ["Canva", "最快輸出漂亮海報，但圖表細節要自行檢查"],
    ["PowerPoint", "最容易給全組改，但 A0 輸出前要確認字體與解析度"],
    ["Streamlit", "現場互動 demo：策略切換、KPI、地圖"],
  ];
  tools.forEach((t, i) => note(s, `${t[0]}\n${t[1]}`, 0.8 + (i % 2) * 5.85, 1.55 + Math.floor(i / 2) * 1.45, 5.1, 0.9, "232B3A"));
  s.addText("建議最後交付", { x: 0.8, y: 5.0, w: 2.8, h: 0.24, fontSize: 12, bold: true, color: "FFFFFF", margin: 0 });
  s.addText("A0 PDF / 前端 demo / repo QR code / 1 分鐘講稿 / 3 分鐘講稿", {
    x: 0.8, y: 5.45, w: 9.5, h: 0.35, fontSize: 16, bold: true, color: "FFFFFF", margin: 0,
  });
}

pptx.writeFile({ fileName: OUT });
console.log(OUT);
