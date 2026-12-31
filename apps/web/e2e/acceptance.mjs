/**
 * Real-browser test of the test screen itself, on the invented sample only.
 *
 * Needs the running application (scripts/start_app.ps1), then: node e2e/acceptance.mjs
 * CHROME_PATH chooses the browser.
 */

import { chromium } from "playwright-core";

const CHROME_PATH =
  process.env.CHROME_PATH ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const BASE_URL = process.env.E2E_URL ?? "http://127.0.0.1:3000";
const WAIT = 300_000;

const browser = await chromium.launch({
  executablePath: CHROME_PATH,
  args: process.env.CI_NO_SANDBOX ? ["--no-sandbox", "--no-proxy-server"] : [],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const problems = [];
page.on("pageerror", (error) => problems.push(error.message));

const button = (name, options = {}) => page.getByRole("button", { name, ...options });
const heading = (name) =>
  page.getByRole("heading", { name, exact: true }).waitFor({ timeout: WAIT });
const settled = () => page.locator('.bench[aria-busy="false"]').waitFor({ timeout: WAIT });
const step = (name) => page.locator(".flow button", { hasText: name }).click();
const pass = (text) => console.log(`PASS ${text}`);

try {
  await page.goto(BASE_URL, { waitUntil: "networkidle" });
  await button("Testler", { exact: true }).click();
  await button("Bütün testleri çalıştır").click();
  const result = page.getByText(/\d+ \/ \d+ test geçti/);
  await result.waitFor({ timeout: WAIT * 4 });
  const [passed, total] = (await result.innerText()).match(/\d+/g);
  if (passed !== total) throw new Error(await page.locator(".check-bad").allInnerTexts());
  await page.locator(".checks > li > details > summary").first().click();
  if (!(await page.locator(".exchanges > li").first().isVisible())) throw new Error("Döküm yok");
  pass(`Testler sayfası ${passed} / ${total}`);

  await button("Ana sayfa").click();
  await button("Örnek buluşu aç").click();
  await page.locator(".hero").waitFor({ timeout: WAIT });
  await button("Devam et").click();
  await heading("Belge yükleme");
  await button("Belgeleri incele").click();
  await heading("Unsur çıkarımı");
  await settled();
  if ((await page.locator(".panel-out .items li").count()) < 3) throw new Error("Çıktı boş");
  pass("Unsur çıkarımının girdisi ve çıktısı görünüyor");

  await button("Adıma git").click();
  const summary = page.getByLabel("Buluşun özeti");
  if ((await summary.inputValue()).length < 40) throw new Error("Özet boş");
  pass("Buluşun özeti teknik incelemede duruyor");
  await button("Teknik analizi onayla").click();
  await heading("Kurumsal arama");
  await settled();
  await page.locator(".scroll tbody tr").first().waitFor({ timeout: WAIT });
  if (!(await page.locator(".scroll tbody tr").count())) throw new Error("Aday yok");
  pass("Arama puanları görünüyor");

  await button("Adıma git").click();
  while (!(await button("Koruma stratejisine geç").isEnabled())) {
    await page.locator(".nav-item:not(:has(.numeral-ok))").first().click();
    await button("Terimi onayla", { exact: true }).click();
    await page.getByText(/terimi onaylandı/).waitFor({ timeout: WAIT });
    await settled();
  }
  await button("Koruma stratejisine geç").click();
  await heading("Strateji onayı");
  await settled();
  await button("Stratejiyi onayla, istemleri yaz").click();
  await heading("İstem onayı");
  await settled();
  await button("İstemleri onayla").click();
  await heading("Son onay ve Word");
  await settled();
  await button("Tarifnameyi onayla").click();
  await page.locator(".stamp").waitFor({ timeout: WAIT });
  await settled();
  const [file] = await Promise.all([
    page.waitForEvent("download"),
    button("Tam metni indir (Word)").click(),
  ]);
  pass(`Uzman onayları ve Word çıktısı: ${file.suggestedFilename()}`);

  await step("Tarifname yazımı");
  await heading("Tarifname yazımı");
  await button("Yeniden çalıştır").click();
  await page.getByText("Tarifname yeniden yazıldı").waitFor({ timeout: WAIT });
  await settled();
  pass("Adım yeniden çalıştırılabiliyor");
  await button("Çalışma kaydı").click();
  if ((await page.locator(".runs > li").count()) < 8) throw new Error("Kayıt eksik");
  pass("Çalışma kaydı görünüyor");
  if (problems.length) throw new Error(problems.join("\n"));
} finally {
  await browser.close();
}
