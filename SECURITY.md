# Security Policy

## Supported Versions

Only the latest version on the `main` branch is actively maintained with security updates.

| Version / Branch | Supported          |
| ---------------- | ------------------ |
| `main` (latest)  | :white_check_mark: |
| Older commits    | :x:                |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately using one of the following methods:
- **GitHub Security Advisories:** Go to the **Security** tab of this repository and click **Report a vulnerability**.
- **Email:** Send details to `kvsrd13@outlook.com`.

### What to Include
- A brief description of the vulnerability and its potential impact.
- Step-by-step instructions or a proof-of-concept to reproduce the issue.
- Affected files, endpoints, or dependencies (if known).

## Response Timeline
- **Acknowledgment:** Within 48–72 hours.
- **Status Update:** Within 7 days with an assessment or planned fix timeline.
- **Fix & Disclosure:** Once patched, we will credit you (if you wish) and publish a fix on `main`.

## Scope
- **In scope:** Exposed API keys/credentials, remote code execution, insecure dependencies, authentication/authorization flaws, and prompt injection leading to unauthorized data or tool access.
- **Out of scope:** General LLM hallucinations, inaccurate travel recommendations, or third-party service outages.
