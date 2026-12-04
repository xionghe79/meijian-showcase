import { test, expect } from "@playwright/test";

test("live mode hides mock data and can recover from preparation failure", async ({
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
          ? { detail: "LIVE_PREPARATION_FAILED" }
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
  await page.getByRole("combobox", { name: "接口模式" }).selectOption("live");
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
    page.getByRole("status").getByText("LIVE_PREPARATION_FAILED"),
  ).toBeVisible();
  await page.getByRole("button", { name: "准备真实分析" }).click();
  await expect(
    page.getByRole("button", { name: "确认本次真实发送" }),
  ).toBeDisabled();
  expect(preparationCount).toBe(2);
  await page.getByLabel("P01 视角").selectOption("front");
  await expect(
    page.getByRole("button", { name: "确认本次真实发送" }),
  ).toHaveCount(0);
});
