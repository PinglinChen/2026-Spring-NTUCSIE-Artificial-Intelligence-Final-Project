const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = __dirname;
const OUT = path.join(ROOT, "LINEGO_A0_Portrait_Poster_Draft.pptx");

const pptx = new pptxgen();
pptx.author = "LINEGO DRL Dispatch Team";
pptx.subject = "A0 portrait workshop poster";
pptx.title = "LINEGO A0 Portrait Poster Draft";
pptx.company = "NTU AI Final Project";
pptx.lang = "zh-TW";
pptx.theme = {
  headFontFace: "Aptos Display",
  bodyFontFace: "Aptos",
  lang: "zh-TW",
};

// A0 portrait ratio, scaled to PowerPoint-safe inches.
pptx.defineLayout({ name: "A0_PORTRAIT", width: 33.1, height: 46.8 });
pptx.layout = "A0_PORTRAIT";
pptx.margin = 0;

const C = {
  bg: "F6F4EF",
  ink: "18212F",
  mute: "667085",
  line: "D6D3CB",
  panel: "FFFFFF",
  teal: "0F766E",
  blue: "2563EB",
  red: "E11D48",
  amber: "D97706",
  slate: "273142",
};

const imgs = {
  pred: path.join(ROOT, "linego_group1_demand_prediction/outputs/regression/plots/prediction_sample_plot.png"),
  feat: path.join(ROOT, "linego_group1_demand_prediction/outputs/regression/plots/feature_importance_plot.png"),
  agg: path.join(ROOT, "linego_group1_demand_prediction/outputs/tweedie/plots/aggregate_prediction_plot.png"),
  train: path.join(ROOT, "models/training_metrics.png"),
};

function exists(p) {
  return fs.existsSync(p);
}

function text(slide, value, x, y, w, h, opts = {}) {
  slide.addText(value, {
    x, y, w, h,
    margin: 0,
    fit: opts.fit || "shrink",
    breakLine: false,
    fontFace: opts.fontFace || "Aptos",
    fontSize: opts.fontSize || 16,
    bold: !!opts.bold,
    color: opts.color || C.ink,
    align: opts.align || "left",
    valign: opts.valign || "top",
    rotate: opts.rotate || 0,
  });
}

function box(slide, x, y, w, h, opts = {}) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h,
    rectRadius: 0.08,
    fill: { color: opts.fill || C.panel },
    line: { color: opts.line || C.line, width: opts.width || 1 },
  });
}

function pill(slide, value, x, y, w, color) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h: 1.05,
    rectRadius: 0.12,
    fill: { color },
    line: { color },
  });
  text(slide, value, x + 0.25, y + 0.28, w - 0.5, 0.35, {
    fontSize: 16,
    bold: true,
    color: "FFFFFF",
    align: "center",
  });
}

function sectionTitle(slide, value, x, y, color) {
  slide.addShape(pptx.ShapeType.rect, {
    x, y, w: 0.32, h: 1.25,
    fill: { color },
    line: { color },
  });
  text(slide, value, x + 0.55, y + 0.08, 12.5, 0.7, {
    fontSize: 28,
    bold: true,
    color: C.ink,
  });
}

function img(slide, imagePath, x, y, w, h, label) {
  if (exists(imagePath)) {
    slide.addImage({ path: imagePath, x, y, w, h });
  } else {
    slide.addShape(pptx.ShapeType.rect, {
      x, y, w, h,
      fill: { color: "F3F4F6" },
      line: { color: C.line, width: 1, dash: "dash" },
    });
    text(slide, label, x + 0.4, y + h / 2 - 0.25, w - 0.8, 0.5, {
      fontSize: 15,
      color: C.mute,
      align: "center",
    });
  }
}

function miniTable(slide, x, y, w, rows) {
  const rowH = 0.78;
  const colW = [w * 0.28, w * 0.24, w * 0.24, w * 0.24];
  rows.forEach((r, i) => {
    let cx = x;
    r.forEach((v, j) => {
      slide.addShape(pptx.ShapeType.rect, {
        x: cx,
        y: y + i * rowH,
        w: colW[j],
        h: rowH,
        fill: { color: i === 0 ? C.slate : "FFFFFF" },
        line: { color: C.line, width: 0.8 },
      });
      text(slide, v, cx + 0.08, y + i * rowH + 0.22, colW[j] - 0.16, 0.26, {
        fontSize: 10.5,
        bold: i === 0,
        color: i === 0 ? "FFFFFF" : C.ink,
        align: "center",
      });
      cx += colW[j];
    });
  });
}

const slide = pptx.addSlide();
slide.background = { color: C.bg };

// Header
slide.addShape(pptx.ShapeType.rect, {
  x: 0, y: 0, w: 33.1, h: 5.3,
  fill: { color: C.ink },
  line: { color: C.ink },
});
text(slide, "LINEGO 智慧車隊派遣與公平性優化系統", 1.35, 0.9, 25.5, 1.1, {
  fontSize: 42,
  bold: true,
  color: "FFFFFF",
  fontFace: "Aptos Display",
});
text(slide, "Demand Prediction + Gymnasium Simulator + DQN Dispatch Policy", 1.42, 2.25, 18.5, 0.55, {
  fontSize: 20,
  color: "D6F5EF",
  bold: true,
});
text(slide, "目標：在完成率、等待時間、平台收益與司機收益公平性之間取得平衡。", 1.42, 3.28, 22.5, 0.6, {
  fontSize: 18,
  color: "FFFFFF",
});
pill(slide, "真實 trip_driver_log", 22.2, 1.0, 3.3, C.teal);
pill(slide, "15 維 State", 25.8, 1.0, 2.5, C.blue);
pill(slide, "DQN Policy", 28.55, 1.0, 2.4, C.red);

// Pipeline band
box(slide, 1.15, 6.2, 30.8, 4.2, { fill: "FFFFFF", line: "FFFFFF" });
text(slide, "系統架構", 1.65, 6.65, 4, 0.55, { fontSize: 28, bold: true, color: C.ink });
const nodes = [
  ["LINEGO logs", "parquet 資料"],
  ["D_hat", "未來需求預測"],
  ["TaxiDispatchEnv", "模擬市場"],
  ["DQN Agent", "派遣決策"],
  ["KPI", "效率 + 公平"],
];
nodes.forEach((n, i) => {
  const x = 2.0 + i * 5.75;
  box(slide, x, 7.55, 4.25, 1.55, { fill: ["ECFDF5", "EFF6FF", "FFF7ED", "FFF1F2", "F8FAFC"][i], line: C.line });
  text(slide, n[0], x + 0.28, 7.85, 3.6, 0.35, { fontSize: 16, bold: true, color: C.ink, align: "center" });
  text(slide, n[1], x + 0.28, 8.38, 3.6, 0.25, { fontSize: 11.5, color: C.mute, align: "center" });
  if (i < nodes.length - 1) {
    slide.addShape(pptx.ShapeType.line, {
      x: x + 4.42, y: 8.28, w: 1.1, h: 0,
      line: { color: C.teal, width: 2.0, endArrowType: "triangle" },
    });
  }
});

// Section 1 Demand
box(slide, 1.15, 11.35, 30.8, 10.35, { fill: "FFFFFF" });
sectionTitle(slide, "1. 組一：需求預測 D_hat", 1.65, 12.0, C.teal);
text(slide, "將 trip-level logs 聚合為 grid-time dataset，預測下一個 15 分鐘的需求量。D_hat 進入組二 state，提供 DRL 對未來供需壓力的前瞻訊號。", 1.72, 13.32, 13.0, 1.0, {
  fontSize: 15,
  color: C.ink,
});
img(slide, imgs.pred, 1.75, 14.65, 13.7, 5.65, "prediction_sample_plot.png");
img(slide, imgs.feat, 16.5, 13.2, 13.85, 7.1, "feature_importance_plot.png");

// Section 2 Env
box(slide, 1.15, 22.55, 30.8, 10.8, { fill: "FFFFFF" });
sectionTitle(slide, "2. 組二：Gymnasium 派遣模擬環境", 1.65, 23.2, C.blue);
text(slide, "核心交付：TaxiDispatchEnv。每個 step 接收 action，推進司機與訂單狀態，回傳 observation、reward 與 KPI。", 1.72, 24.52, 13.2, 0.8, {
  fontSize: 15,
});
box(slide, 1.75, 25.9, 8.9, 5.8, { fill: "F8FAFC" });
text(slide, "15 維 Observation", 2.15, 26.35, 4.8, 0.45, { fontSize: 20, bold: true, color: C.blue });
text(slide, "供給：idle / pickup / trip\n壓力：pending / wait / cancel\n公平：income_gini\n司機：fatigue / accept_rate\n預測：dhat_norm\n空間：距離、密度、變異", 2.15, 27.15, 7.8, 2.9, {
  fontSize: 13.5,
  color: C.ink,
});
box(slide, 11.35, 25.9, 8.9, 5.8, { fill: "F8FAFC" });
text(slide, "Action Space", 11.75, 26.35, 4.8, 0.45, { fontSize: 20, bold: true, color: C.blue });
text(slide, "Discrete(top_k + 1)\n0：不派單 / 探索\n1..K：選 Top-K 候選司機\n\n降低 action space，讓 DQN 更容易收斂。", 11.75, 27.15, 7.8, 2.9, {
  fontSize: 13.5,
});
box(slide, 20.95, 25.9, 9.55, 5.8, { fill: "F8FAFC" });
text(slide, "Reward", 21.35, 26.35, 4.8, 0.45, { fontSize: 20, bold: true, color: C.blue });
text(slide, "正向：完成訂單、收益、成功派遣\n負向：等待、取消、Gini、失敗 action\n\n用 reward 把營運效率與收益公平性放進同一個學習目標。", 21.35, 27.15, 8.4, 2.9, {
  fontSize: 13.5,
});
const fsm = ["IDLE", "TO_PICKUP", "ON_TRIP", "IDLE / RESTING"];
fsm.forEach((v, i) => {
  const x = 4.0 + i * 6.7;
  pill(slide, v, x, 32.15, 3.1, [C.teal, C.blue, C.red, C.amber][i]);
  if (i < fsm.length - 1) {
    slide.addShape(pptx.ShapeType.line, {
      x: x + 3.25, y: 32.68, w: 3.1, h: 0,
      line: { color: C.ink, width: 1.8, endArrowType: "triangle" },
    });
  }
});

// Section 3 DRL
box(slide, 1.15, 34.25, 30.8, 8.4, { fill: "FFFFFF" });
sectionTitle(slide, "3. 組三：DQN 決策與策略比較", 1.65, 34.9, C.red);
img(slide, imgs.train, 1.75, 36.15, 13.2, 5.3, "models/training_metrics.png");
text(slide, "比較策略", 16.25, 36.1, 4.0, 0.45, { fontSize: 22, bold: true, color: C.ink });
miniTable(slide, 16.25, 37.0, 13.4, [
  ["Policy", "Completed", "Wait", "Gini"],
  ["nearest", "高", "中", "偏高"],
  ["fair", "中高", "中", "較低"],
  ["random", "不穩", "高", "不穩"],
  ["DQN", "以實驗數值替換", "以實驗數值替換", "以實驗數值替換"],
]);
text(slide, "Workshop 現場建議固定 seed，展示 nearest / fair / DQN 在 completed、cancelled、avg wait、income_gini、revenue 的差異。", 16.25, 41.25, 12.8, 0.9, {
  fontSize: 14,
});

// Footer
slide.addShape(pptx.ShapeType.rect, {
  x: 0, y: 44.2, w: 33.1, h: 2.6,
  fill: { color: C.ink },
  line: { color: C.ink },
});
text(slide, "Demo flow：海報架構 → Streamlit 戰情室 → baseline vs DQN → 公平性 Gini", 1.25, 44.9, 20.0, 0.45, {
  fontSize: 18,
  bold: true,
  color: "FFFFFF",
});
text(slide, "GitHub: tsai0120/linego-drl-dispatch", 22.8, 44.92, 8.5, 0.35, {
  fontSize: 15,
  color: "D6F5EF",
  align: "right",
});

pptx.writeFile({ fileName: OUT });
console.log(OUT);
