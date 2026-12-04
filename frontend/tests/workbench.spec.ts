import { test, expect } from '@playwright/test';

test('local HTTP mock consent, report and cleanup', async ({ page }) => {
  await page.goto('/');
  const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGklEQVR4nO3BAQ0AAADCoPdP7WYOoAAAALoBDCAAATV8oiUAAAAASUVORK5CYII=', 'base64');
  for (const id of ['P01', 'P02']) {
    await page.getByLabel(`选择 ${id} 照片`).setInputFiles({ name: 'synthetic.png', mimeType: 'image/png', buffer: image });
  }
  await expect(page.getByRole('checkbox', { name: /我确认照片使用授权/ })).toHaveCount(0);
  await expect(page.getByRole('button', { name: '上传到本机并准备' })).toBeEnabled();
  await page.getByRole('button', { name: '上传到本机并准备' }).click();
  await expect(page.getByRole('checkbox', { name: /确认本次执行/ })).toBeVisible();
  await page.getByRole('checkbox', { name: /确认本次执行/ }).check();
  await page.getByRole('button', { name: '执行本次 Mock' }).click();
  await expect(page.getByText('当前状态来自本机 Mock 接口报告，照片未进行识别。')).toBeVisible();
  const deleted = page.waitForResponse(response => response.request().method() === 'DELETE' && response.url().includes('/api/v1/mock/sessions/'));
  await page.getByRole('button', { name: '清空照片' }).click();
  expect((await deleted).status()).toBe(200);
  await expect(page.getByText('当前状态来自本机 Mock 接口报告，照片未进行识别。')).toHaveCount(0);
});

for (const width of [1366, 1920, 390]) {
  test(`navigation and evidence at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: width === 390 ? 844 : 768 });
    await page.goto('/');
    await expect(page.getByRole('heading', { name: '部分观察可供查看' })).toBeVisible();
    await expect(page.locator('.region')).toHaveCount(34);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await page.getByRole('button', { name: /查看演示引用/ }).click();
    await expect(page.locator('.panel-header').getByText(/演示引用/)).toBeVisible();
    await page.getByLabel('搜索部位').fill('INNER_C');
    await expect(page.locator('.region')).toHaveCount(1);
    await page.locator('.region').click();
    await expect(page.locator('.detail-title h2')).toHaveText('内 C 单段');
    await page.getByLabel('搜索部位').fill('不存在');
    await expect(page.getByText('没有匹配部位')).toBeVisible();
    await page.getByRole('button', { name: '重置筛选' }).click();
    await expect(page.locator('.region')).toHaveCount(34);
    await page.screenshot({ path: testInfo.outputPath(`workbench-${width}.png`), fullPage: true });
  });
}

test('local preview, reset and failure scenario', async ({ page }) => {
  const requests: string[] = [];
  page.on('request', request => requests.push(request.url()));
  await page.goto('/');
  const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGklEQVR4nO3BAQ0AAADCoPdP7WYOoAAAALoBDCAAATV8oiUAAAAASUVORK5CYII=', 'base64');
  await page.getByLabel('选择 P01 照片').setInputFiles({ name: 'synthetic.png', mimeType: 'image/png', buffer: image });
  await expect(page.getByAltText('P01 本地预览')).toBeVisible();
  await page.getByRole('button', { name: '双图并排' }).click();
  await expect(page.locator('.photo-canvas')).toHaveCount(2);
  await page.getByRole('button', { name: '清空照片' }).click();
  await expect(page.locator('.photo-canvas img')).toHaveCount(0);
  await page.getByRole('combobox').first().selectOption('failure');
  await expect(page.getByRole('heading', { name: '本次演示报告未生成' })).toBeVisible();
  await page.getByRole('button', { name: /技术详情与版本/ }).click();
  await expect(page.locator('dd').getByText('MODEL_OUTPUT_INVALID · candidate_contract')).toBeVisible();
  expect(requests.every(url => url.startsWith('http://127.0.0.1:5273/') || url.startsWith('blob:'))).toBe(true);
});
