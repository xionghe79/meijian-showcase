import {test,expect} from '@playwright/test';

test('synthetic report and source controls fit a narrow screen',async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.goto('/?demo=1');
  await page.getByRole('button',{name:'载入完整合成演示',exact:true}).click();
  await expect(page.getByRole('region',{name:'问这份报告'})).toBeVisible();
  await expect(page.getByRole('button',{name:'清空演示',exact:true})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await page.getByRole('button',{name:'清空演示',exact:true}).click();
});
