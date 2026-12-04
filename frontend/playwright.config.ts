import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  use: { baseURL: 'http://127.0.0.1:5273', browserName: 'chromium' },
  webServer: [{
    command: '..\\.venv\\Scripts\\python.exe -B -m meijian_v2',
    url: 'http://127.0.0.1:8870/health',
    reuseExistingServer: true,
  }, {
    command: 'npm run dev -- --port 5273 --strictPort',
    url: 'http://127.0.0.1:5273',
    reuseExistingServer: true,
  }],
});
