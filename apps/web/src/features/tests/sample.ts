/** An invented valve system: safe to send anywhere and easy to check by eye. */

import type { DocumentRole } from "@/lib/api";

export const SAMPLE_TITLE = "Akış hattı basınç kontrol sistemi";

const TEXTS: Array<[DocumentRole, string, string]> = [
  [
    "inventor_qa",
    "soru-cevap.txt",
    [
      "Mevcut sistemlerde akış hattındaki basınç elle ayarlanır ve ani yükselmelere geç yanıt verilir.",
      "S1) Basınç nasıl izleniyor ve ayarlanıyor?",
      "Sensör (12) akış hattındaki basıncı ölçer.",
      "Kontrolör (20) sensör verisine göre valfi ayarlar.",
      "Valf (30) akışkan debisini sınırlar.",
      "Gövde (40) sensör, kontrolör ve valfi taşır.",
    ].join("\n\n"),
  ],
  [
    "research_report",
    "arastirma-raporu.txt",
    [
      "D1 belgesi yalnızca kompresör anlatmaktadır.",
      "Sensör (12) ile Kontrolör (20) kombinasyonu savunulmalıdır.",
      "Valf (30) bağımlı istemde korunabilir.",
    ].join(" "),
  ],
  ["prior_art_reference", "D1.txt", "Kompresör (70) havayı sıkıştırır."],
];

function drawing(): Promise<File> {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 300;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#fff";
  g.fillRect(0, 0, 640, 300);
  g.strokeStyle = g.fillStyle = "#111";
  g.lineWidth = 2;
  g.font = "18px sans-serif";
  g.textAlign = "center";
  g.strokeRect(20, 40, 600, 220);
  g.fillText("Gövde (40)", 320, 30);
  for (const [x, label] of [
    [50, "Sensör (12)"],
    [250, "Kontrolör (20)"],
    [450, "Valf (30)"],
  ] as const) {
    g.strokeRect(x, 110, 140, 70);
    g.fillText(label, x + 70, 150);
  }
  for (const x of [190, 390]) {
    g.beginPath();
    g.moveTo(x, 145);
    g.lineTo(x + 60, 145);
    g.stroke();
  }
  return new Promise((resolve) =>
    canvas.toBlob((blob) => resolve(new File([blob!], "sekil-1.png", { type: "image/png" }))),
  );
}

export async function sampleFiles(): Promise<Array<{ role: DocumentRole; file: File }>> {
  return [
    ...TEXTS.map(([role, name, text]) => ({
      role,
      file: new File([text], name, { type: "text/plain" }),
    })),
    { role: "technical_drawing" as const, file: await drawing() },
  ];
}
