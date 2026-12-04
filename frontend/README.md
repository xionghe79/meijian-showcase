# Frontend

React/TypeScript/Vite portfolio workbench. Run npm ci, then npm run dev from this
directory after starting the backend from the repository root. Default frontend
port is 5273; /api proxies to 127.0.0.1:8870.

Use /?demo=1 for the no-key, no-photo complete synthetic report workflow.
The root page retains upload/preview Mock flows and the separately confirmed real
adapter. Both require the local backend for API interactions; vite preview alone
is not a deployment of the backend API.

npm test runs Playwright with local temporary services when absent; npm run build
checks TypeScript and builds assets. Install Chromium with npx playwright install
chromium on a new machine. Tests use generated geometry and explicitly synthetic
reports. The screenshot produced by public-demo.spec.ts contains no real person.
