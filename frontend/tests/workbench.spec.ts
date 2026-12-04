import {test,expect} from '@playwright/test';

for(const width of [1366,1920,390]) {
  test(`clean upload workspace at ${width}px`,async({page},testInfo)=>{
    await page.setViewportSize({width,height:width===390?844:900});
    await page.goto('/');
    await expect(page.getByRole('heading',{name:'准备本次分析'})).toBeVisible();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
    await page.screenshot({path:testInfo.outputPath(`rose-workspace-${width}.png`),fullPage:true});
  });
}

test('local photo preview, validation and cleanup without requests',async({page})=>{
  const calls:string[]=[];
  page.on('request',request=>{if(request.url().includes('/api/'))calls.push(request.url());});
  await page.goto('/');
  const input=page.getByLabel('选择 P01 照片');
  await input.setInputFiles({name:'invalid.txt',mimeType:'text/plain',buffer:Buffer.from('not an image')});
  await expect(page.getByText('请选择 8 MiB 以内的 JPEG 或 PNG 照片。')).toBeVisible();
  const image=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGklEQVR4nO3BAQ0AAADCoPdP7WYOoAAAALoBDCAAATV8oiUAAAAASUVORK5CYII=','base64');
  await input.setInputFiles({name:'synthetic.png',mimeType:'image/png',buffer:image});
  await expect(page.getByAltText('P01 本地预览')).toBeVisible();
  await page.getByRole('button',{name:'双图并排'}).click();
  await expect(page.locator('.photo-canvas')).toHaveCount(2);
  await page.getByRole('button',{name:'清空照片'}).click();
  await expect(page.locator('.photo-canvas img')).toHaveCount(0);
  await expect(page.getByRole('button',{name:'准备真实分析'})).toBeDisabled();
  expect(calls).toEqual([]);
});
