// Walk projects → project → suite → race → comparison → experiment → episode and save full-page screenshots at desktop and
// phone width, in dark and light.
//
//   WEB_URL=http://localhost:3000 OUT_DIR=/tmp/shots PROJECT=harness-eval npm run screenshots
//
// Signs in through the real form with ROBOMCP_API_KEY / ROBOMCP_KEY_FILE when the app asks for it; with
// ROBOMCP_DEV_API_KEY set on the dev server no sign-in is needed. Uses an installed Chrome (CHROME_PATH, default:
// macOS Google Chrome) through playwright-core, so no browser download is needed. The key is never printed.
// ONLY=episode,compare limits the captured pages; SUITE=kitting picks the suite (default: the first listed).
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";

const base = process.env.WEB_URL ?? "http://localhost:3000";
const out = process.env.OUT_DIR ?? "screenshots";
const chrome = process.env.CHROME_PATH ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const key = process.env.ROBOMCP_API_KEY ?? (process.env.ROBOMCP_KEY_FILE && readFileSync(process.env.ROBOMCP_KEY_FILE, "utf8").trim());
const only = process.env.ONLY?.split(",");
mkdirSync(out, { recursive: true });

const VIEWPORTS = { desktop: { width: 1440, height: 900 }, phone: { width: 400, height: 860 } };

// WebGL for the 3D replay: headless Chrome has no GPU, so use SwiftShader through ANGLE.
const browser = await chromium.launch({
  executablePath: chrome,
  headless: true,
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
try {
  // Discover the pages once, on a desktop dark context.
  const ctx = await browser.newContext({ viewport: VIEWPORTS.desktop, colorScheme: "dark" });
  const page = await ctx.newPage();
  await page.goto(`${base}/`);
  if (page.url().includes("/sign-in")) {
    if (!key) throw new Error("the app asks for sign-in: set ROBOMCP_API_KEY or ROBOMCP_KEY_FILE");
    await page.fill('input[name="key"]', key);
    await Promise.all([page.waitForURL((u) => !u.pathname.startsWith("/sign-in")), page.click('button[type="submit"]')]);
    const cookie = (await ctx.cookies()).find((c) => c.name === "robomcp_key");
    if (!cookie?.httpOnly || cookie.sameSite !== "Lax") throw new Error("session cookie must be httpOnly + SameSite=Lax");
  }

  const urls = { projects: `${base}/` };
  const projectLinks = page.locator("main a[href^='/projects/']");
  const wanted = process.env.PROJECT ? projectLinks.filter({ hasText: process.env.PROJECT }) : projectLinks;
  await wanted.first().click();
  await page.waitForURL(/\/projects\//);
  await page.waitForLoadState("networkidle");
  urls.project = page.url();
  const suiteLinks = page.locator(`main a[href*="/suites/${process.env.SUITE ? encodeURIComponent(process.env.SUITE) : ""}"]`);
  if (await suiteLinks.count()) {
    const href = await suiteLinks.first().evaluate((a) => a.href);
    urls.suite = href.replace(/\/race.*$/, "").replace(/\?.*$/, "");
    urls.race = `${urls.suite}/race`;
  }
  const boxes = page.locator('input[type="checkbox"][aria-label^="Compare"]');
  if ((await boxes.count()) >= 2) {
    await boxes.nth(0).check();
    await Promise.all([page.waitForURL(/\/compare\?/), boxes.nth(1).check()]);
    urls.compare = page.url();
    await page.goto(urls.project);
  }
  // Prefer an experiment with a failed episode: its replay is the interesting one.
  const experiments = await page.locator("main a[href^='/experiments/']").evaluateAll((as) => [...new Set(as.map((a) => a.href))]);
  for (const href of experiments) {
    await page.goto(href);
    const failed = page.locator('a[data-status="failed"][href^="/episodes/"]');
    if (!urls.experiment || (await failed.count())) {
      urls.experiment = href;
      const anyEpisode = page.locator('main a[href^="/episodes/"]');
      if (await anyEpisode.count()) {
        urls.episode = await ((await failed.count()) ? failed.first() : anyEpisode.first()).evaluate((a) => a.href);
      }
    }
    if (await failed.count()) break;
  }
  if (process.env.EPISODE_URL) urls.episode = process.env.EPISODE_URL;
  const storage = await ctx.storageState();
  await ctx.close();

  for (const [vp, viewport] of Object.entries(VIEWPORTS)) {
    for (const scheme of ["dark", "light"]) {
      const c = await browser.newContext({ viewport, colorScheme: scheme, storageState: storage, deviceScaleFactor: 2 });
      const p = await c.newPage();
      for (const [name, url] of Object.entries(urls)) {
        if (only && !only.includes(name)) continue;
        await p.goto(url);
        await p.waitForLoadState("networkidle");
        if (name === "race") {
          await p.locator("body").click({ position: { x: 1, y: 1 } });
          await p.keyboard.press("End"); // every lane at its end: outcomes shown
          await p.waitForTimeout(Number(process.env.SETTLE_MS ?? 6000));
        }
        if (name === "episode") {
          await p.locator("body").click({ position: { x: 1, y: 1 } });
          if (process.env.EPISODE_STEP) await p.goto(`${url}#step-${process.env.EPISODE_STEP}`);
          else await p.keyboard.press("End"); // the last step: where the eval check reads the scene
          await p.waitForTimeout(Number(process.env.SETTLE_MS ?? 4000)); // model load + camera settle
        }
        const file = join(out, `${name}-${vp}-${scheme}.png`);
        await p.screenshot({ path: file, fullPage: true, timeout: 120000 });
        console.log(file);
      }
      await c.close();
    }
  }
} finally {
  await browser.close();
}
