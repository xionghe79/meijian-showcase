import { test, expect } from "@playwright/test";

for (const [code, message] of [
  ['MODEL_NOT_CONFIGURED', '尚未配置模型服务'],
  ['LIVE_SESSION_BUSY', '已有分析会话占用，请在原页面清空照片；若原页面已关闭，可等待会话过期或重启本地后端。'],
  ['UNEXPECTED_PRIVATE_DETAIL', '本地请求未成功，请重新核对当前会话或本地服务。'],
]) {
test(`preparation failure is Chinese and recoverable: ${code}`, async ({
  page,
}) => {
  let serial = 0;
  let preparationCount = 0;
  await page.route("**/api/v1/live/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    let json: unknown = {};
    let status = 200;
    if (path.endsWith("/sessions"))
      json = { id: String(++serial), token: "synthetic-token" };
    if (path.endsWith("/prepare")) {
      preparationCount += 1;
      status = preparationCount === 1 ? 422 : 200;
      json =
        status === 422
          ? { detail: code }
          : {
              revision: 2,
              challenge: "synthetic-challenge",
              model: "synthetic-provider",
              fee_notice: "test only",
            };
    }
    await route.fulfill({ status, json });
  });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "部分观察可供查看" }),
  ).toBeHidden();
  await expect(page.getByRole("button", { name: /查看演示引用/ })).toBeHidden();
  const image = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGklEQVR4nO3BAQ0AAADCoPdP7WYOoAAAALoBDCAAATV8oiUAAAAASUVORK5CYII=",
    "base64",
  );
  for (const id of ["P01", "P02"])
    await page
      .getByLabel(`选择 ${id} 照片`)
      .setInputFiles({
        name: "synthetic.png",
        mimeType: "image/png",
        buffer: image,
      });
  await page.getByRole("checkbox", { name: /确认已成年/ }).check();
  await page.getByRole("button", { name: "准备真实分析" }).click();
  await expect(
    page.getByRole("status").getByText(message, {exact:true}),
  ).toBeVisible();
  await page.getByRole("button", { name: "准备真实分析" }).click();
  await expect(
    page.getByRole("button", { name: "确认本次真实发送" }),
  ).toBeDisabled();
  await expect(page.locator('.analysis-form dl')).toHaveCount(0);
  await expect(page.getByText('请求模型：synthetic-provider')).toBeHidden();
  await page.getByText('查看接收服务', { exact: true }).click();
  await expect(page.getByText('请求模型：synthetic-provider')).toBeVisible();
  expect(preparationCount).toBe(2);
  await page.getByLabel("P01 视角").selectOption("front");
  await expect(
    page.getByRole("button", { name: "确认本次真实发送" }),
  ).toHaveCount(0);
});

}
