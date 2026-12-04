import {test,expect} from '@playwright/test';

for (const path of ['/', '/?demo=1']) {
  test(`direct analysis entry without sample UI: ${path}`,async({page})=>{
    await page.goto(path);
    await expect(page.getByRole('button',{name:'准备真实分析'})).toBeVisible();
    await expect(page.getByRole('button',{name:'准备真实分析'})).toBeDisabled();
    await expect(page.getByLabel('选择 P01 照片')).toHaveCount(1);
    await expect(page.getByLabel('选择 P02 照片')).toHaveCount(1);
    await expect(page.locator('body')).not.toContainText(/合成演示|交互原型|演示场景|接口模式|固定 Mock/);
    await expect(page.getByRole('tab')).toHaveCount(0);
    expect(await page.locator('.app').evaluate(el=>getComputedStyle(el).backgroundColor)).toBe('rgb(245, 238, 249)');
  });
}
