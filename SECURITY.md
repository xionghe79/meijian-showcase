# Security and privacy boundaries

Run locally on Windows. This snapshot is not hardened or approved for public
hosting, multi-user access or medical decision-making. Do not expose the development
ports to a LAN or the internet. No deployment or CI/CD infrastructure is included.

The no-key full demo constructs synthetic report data and draws diagrams in memory.
It does not read .env, accept uploaded photos or call an external model. The separate
optional real mode requires explicit preparation and per-call confirmation. Configured
credentials are not authorization. Failure or timeout can still incur a provider fee.

Do not commit API keys, real photographs, health backgrounds or individual reports.
The published images are the explicitly generated preview under frontend/public/assets
and the workspace and synthetic fixture captures under docs/assets.
Sessions expire in process memory; refreshing the browser or restarting the backend
does not provide saved-session recovery. A request already received by a third party
cannot be withdrawn by clearing the local UI.

The project has no dedicated security response service or invented contact address.
Before any public release, the owner should configure a real reporting channel.
Do not post secrets or personal data in public issues. If a real credential is ever
exposed, revoke it at its issuer rather than relying only on deleting a file.
